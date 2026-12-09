# Fast test suite details

Long form of the **Tests** section in AGENTS.md: how the fast/offline suite is put together and which traps make a test
silently skip or hang. Trigger: adding/moving a test file, debugging a skipped case, or touching
`iopaint/tests/conftest.py`.

- `pytest -m "not slow" -q` from the repo root is the fast/offline suite: no weights, no GPU, no frontend build
  (~2min on a CPU box). `pytest.ini` declares the `slow` marker; weight-heavy files opt out with a module-level
  `pytestmark = pytest.mark.slow`, so new test files are never missed by hand-maintained lists. Drop that line only if
  the file is genuinely weightless, or mark the individual weightless cases instead when one file holds both
  (`test_moebius.py`'s two `_cudnn_disabled` cases).
- `iopaint/tests/conftest.py` exposes a session-scoped `iopaint_server` that spawns `python -m iopaint start --model cv2
  --device cpu` on a **free port** (`bind(("", 0))`, never 8080) and polls until it accepts connections. It also pins
  `IOPAINT_LOCALE=en` before any test module imports, so a test asserting non-English CLI text must set the env var
  itself (see docs/agents/i18n.md).
- Tests that construct `ApiConfig(port=8080)` (`test_api.py`, `test_local_models.py`) drive the app through in-process
  `TestClient`, so they do not bind a port at all.
- `cv2` has no weights (`OpenCV2.is_downloaded()` returns `True`). The `slow` set downloads diffusion/erase/plugin
  checkpoints into the model dir; `iopaint/tests/utils.py:check_device()` skips cuda/mps when unavailable; cpu runs use
  2 steps.
- `test_cli.py:test_valid_input_dir` patches `iopaint.api.Api.launch` — `cli.py:start` really calls `api.launch()`
  (uvicorn, blocking), so un-mocking it hangs the test and grabs a port.
- `test_webui.py` is Playwright and `importorskip`s itself, so it silently never runs unless you
  `pip install playwright && playwright install chromium`. It also skips itself when `iopaint/web_app` is missing (it
  drives the real built frontend), so a fresh clone without Node still passes. The `webui` CI job installs chromium and
  builds the frontend first, so it actually runs there — and it fails for real if the frontend regresses. It is a
  **fast** test (not under `-m slow`), and `scripts/check.sh` runs it too. Details: docs/agents/playwright.md.

## Canonical-state tests (`iopaint/tests/test_canonical.py`)

The revision cache keeps decoded pixels as the single source of truth (the "box contract", docs/agents/architecture.md
`## Revisions`). A new guard belongs in this file when it is about **what canonical must satisfy**, not about one model
or one route. Rules that make those assertions worth keeping:

- **Assert the invariant, not the incident.** The shared `_assert_cache_invariants(cache, pinned=...)` is the centre of
  the file: byte accounting equals the sum of live entries, pins are returned, every `_revisions`/`_aliases` key belongs
  to a live revision at a generation `floor ≤ gen ≤ generation`, `_steps` cover `(floor, generation]` contiguously, and no
  dropped undo step declares a block outside `changed_blocks`. Call it after every mutation in every test — a failure then
  names the layer that broke instead of surfacing later as "pixel differs by 1".
- **Every ownership claim needs a mutation probe.** "The cache copied it" is only proven by writing into the caller's
  array afterwards and asserting canonical did not move; `np.shares_memory` alone passes for a copy of a copy. Do that for
  the create input, the `commit` result (same-size *and* shape-change branch), the alpha, and the `snapshot` return.
- **Generation bookkeeping has two directions.** Any test that rewinds must also assert what happens to the future: the
  dropped revision, its global token, and its alias must all miss, and re-submitting *different* content at the same
  generation number must not resurrect the old alias. Aliases are keyed by revision token, never by generation.
- **`changed_blocks` is checked against real pixels, not against itself.** Compare it to
  `_changed_block_mask(np.any(canonical != floor_state, axis=2))` (superset direction only: over-claiming is safe,
  under-claiming corrupts DCT export) and, for per-revision checks, against `base_blocks | steps ≤ gen`. A test that only
  asserts "blocks shrank after rewind" drifts from the mechanism as soon as keyframe trimming is involved.
- **Pin/lease tests need a deliberate `pinned=` count.** While a test holds a lease itself, pass `pinned=<count>`;
  otherwise the leak assertion fires on the test's own lease. Concurrency is tested by holding one lease and asserting a
  second `begin_entry` blocks (a flag set by the second thread with a short `Event.wait`), never by timing a `sleep`.
- **API-level canonical tests go through `TestClient(Api(FastAPI(), _minimal_config(tmp_path)))` + `utils.multipart`,
  never the session `iopaint_server`** — canonical state is per-process, and the session server would share one cache
  between tests. Use `model="cv2"` (weightless) and `raise_server_exceptions=False` only when the test needs a 500.
- **Protocol claims are encoded, not header-only.** "The revision hit ignored the uploaded bytes" is proven by uploading a
  deliberately poisoned image and exporting the canonical PNG; "patch bytes are never aliased" by checking
  `X-Image-Patch` is present and that re-uploading those bytes does not resolve to the same revision.
- **Keep it weightless and fast.** The file is in the fast suite (<5s, `pytest -m "not slow"`). No model weights, no
  real server process, no sleeps; synthetic `numpy` frames with a fixed seed. Every assertion must be able to fail:
  before trusting a new case, run it against `git stash push -- iopaint/revision_cache.py` and confirm it goes red for
  the reason you intended (that is how the five ownership/alias/block/dtype cases in this file were validated).

## Benchmarks (local — not in CI)

`benchmarks/` sits outside `pytest.ini`'s `testpaths`, so neither CI nor `scripts/check.sh` collects it. Run it with
`python benchmarks/run.py` (`-k` filters, `IOPAINT_BENCH_GPU=<torch cuda index>` picks the card); cases record through
`benchmarks/harness.py`, and `--bench-save <json>` / `--bench-compare <json>` check a run against a same-machine
baseline (`--bench-max-regression`, default 1.5×, exits non-zero on a regression). Call-count guards assert; timing
numbers are recorded. See benchmarks/README.md and docs/agents/perf-guards.md.

## GPU choice for weight-heavy runs

Local runs hard-code no hardware: comments, docstrings and test fixtures never record this machine's GPU index or name,
free VRAM, driver version or current load — that is state of one box and goes stale on the next. The device is chosen
per run instead: the card that is idle, has the most free VRAM (a run must not be able to OOM the card it shares), and
is strongest by compute, judged from the model name you already know rather than a benchmark run first; `nvidia-smi`
confirms idle/free VRAM and `CUDA_VISIBLE_DEVICES=<idx>` selects the card. The slow suite itself: docs/agents/slow-tests.md.
