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
