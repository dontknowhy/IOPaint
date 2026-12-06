# AGENTS.md

IOPaint = Python backend (`iopaint/`, FastAPI + socket.io, packaged as the `iopaint` CLI) + React/Vite/TS
frontend (`web_app/`) that is compiled into the Python package and served by the backend.

## TOC

- [Coding principles](#coding-principles)
- [Commands](#commands)
- [Health check](#health-check)
- [The backend serves the built frontend](#the-backend-serves-the-built-frontend)
- [Tests](#tests)
- [Architecture](#architecture)
- [Commit messages](#commit-messages)
- [Other gotchas](#other-gotchas)
- [Agent docs index](#agent-docs-index)
- [Multi-batch agent tasks](#multi-batch-agent-tasks)

## Coding principles

Small, boring, in-style diffs: read the target file plus 1–2 files of the same kind and the relevant tests first, reuse
existing helpers, keep the change scoped, add no abstraction or config knob nobody asked for. Say "not sure" instead of
guessing, never edit code you haven't read, never edit a test to make it pass, and run no destructive command (force
push, `rm -rf`, DB writes) or other heavy side effect (server, install, full build, screenshot run) without explicit
approval and a stated reason. For a non-trivial task, post a short execution draft and start after confirmation. A bug
fix ships with a test that fails before it; a feature covers the normal path plus 1–2 edges. Before handing off, run
`bash scripts/check.sh` and report what changed, what was skipped, and what is still uncertain.

This file is part of the change: a new architecture pattern, a new mandatory check, or a recurring pitfall earns 1–2
sentences here, and a statement that no longer matches the code is corrected on the spot — as current behavior, never
as a changelog. Long form: docs/agents/coding-principles.md.

## Commands

Backend (conda env `iopaint`, or `pip install -r requirements.txt`):

- `python -m iopaint start --model lama --port 8080` (also `iopaint start ...` or `python main.py start ...` — all hit
  the same typer app). Use `--model cv2` for a weightless, instant model.
- `iopaint run --model lama --device cpu --image DIR --mask DIR --output OUT` for batch mode; `--mask` may be a single
  file applied to every image.
- Others: `iopaint list`, `iopaint download --model <hf-id>` (the id is a **required option** — bare
  `iopaint download <hf-id>` dies with `Missing option '--model'`), `iopaint start-web-config`,
  `iopaint install-plugins-packages`.
- Model cache = `XDG_CACHE_HOME` (default `~/.cache`). `--model-dir` is a typer callback (`setup_model_dir`) that points
  both `XDG_CACHE_HOME` and `U2NET_HOME` at the directory; it must stay a directory.
- `bash publish.sh [upload]` = build frontend, copy `web_app/dist` → `iopaint/web_app`, `python3 -m build`, optional
  twine.

Frontend (`cd web_app`): `npm run dev` (Vite :5173; `web_app/.env.local` points `VITE_BACKEND` at :8080, no Vite proxy,
so dev is cross-origin; production builds use `/api/v1` unless `import.meta.env.DEV`), `npm run build` (`tsc && vite
build`), `npm run lint` (ESLint 9 flat config, `--max-warnings 0` — warnings fail), `npm run test` (`vitest run`, jsdom,
`src/**/*.test.ts`, config `web_app/vitest.config.ts`) / `npm run test:watch`, `npm run preview`. Dev deps live in
`web_app/node_modules`; Node version in `web_app/.nvmrc` (Vite 7 needs >=22.12).

## Health check

`bash scripts/check.sh` runs, in this order: frontend `lint` + `test` + `build` (in `web_app`), copy `web_app/dist`
into `iopaint/web_app`, `pytest -m "not slow"`, then `python scripts/check_types.py` (skipped with a notice locally when
mypy isn't installed). The frontend comes first on purpose: `test_webui` drives the built UI, so running pytest before
the copy makes it self-skip. It mirrors `.github/workflows/ci.yml` — keep the two in sync; `slow-smoke.yml` is
dispatch-only and not covered by `check.sh` (docs/agents/slow-tests.md).

## The backend serves the built frontend

`iopaint/api.py` mounts the gitignored build output `iopaint/web_app` at `/`. Copy the *contents* of dist, not the dist
dir itself (the latter nests a level too deep and makes `/` 404); `publish.sh` already does this correctly — mirror it:

```bash
cd web_app && npm run build && cd ..
rm -rf iopaint/web_app && cp -r web_app/dist iopaint/web_app
```

## Tests

`pytest -m "not slow" -q` from the repo root is the fast/offline suite (no weights, no GPU, no frontend build).
Weight-heavy files opt out with a module-level `pytestmark = pytest.mark.slow`, so new test files are never missed by a
hand-maintained list. Detail: docs/agents/tests.md; slow suite: docs/agents/slow-tests.md.

## Architecture

Python backend (`iopaint/api.py:Api` owns every `/api/v1/*` route, the middleware, plugins and the static/socket.io
mounts) + a React frontend built into it; `ModelManager` owns the model registry and serializes inference. Everything
else — request/mask contract and limits, per-model internals, plugins, revisions, multipart forms, display preview —
is in docs/agents/architecture.md; perf regressions in docs/agents/perf-guards.md; frontend (zustand store, `api.ts`,
socket.io mount order, Editor mask canvas) in docs/agents/frontend.md.

## Commit messages

House rule: **statement, not changelog** — a commit message states what *is*, not what *changed*, in the same
current-state voice as "Other gotchas" below. Subject is `[<model>老师]主题` (join multiple with `&`), and it must name
a concrete symbol **and** a concrete mechanism noun. Every claim is measured (`待验证` when not); no session narrative;
the message must match `git show --stat HEAD`. Full rule, body shapes and good/bad pairs: docs/agents/commit-messages.md.

## Other gotchas

Ruff is deliberately **not** a dependency any more (it was in `environment.yml` with no config committed, and a
repo-wide `ruff check` reports ~1700 pre-existing findings), so don't reintroduce it as a gate; if you want it locally,
scope checks to the files you touched and never mass-fix. On language: code comments, UI strings and commit subjects are
deliberately CN/EN mixed (subjects are prefixed `[<model>老师]`), so when you edit a file keep the surrounding style and
never translate, delete, or "normalize" existing Chinese text — the mix rule is scoped to code / UI / commit text, while
AGENTS.md itself stays English because agents read it and it descends from the English-speaking upstream.

## Agent docs index

Long-form topics live in `docs/agents/*.md` (all English, like this file). Each entry has the condition for when to
read it:

- `docs/agents/coding-principles.md` — read-before-write, minimal diff, existing conventions, no over-engineering,
  honesty/boundaries, tests that can fail, delivery self-check, documentation duty (trigger: writing or reviewing any
  code change).
- `docs/agents/tests.md` — fast-suite layout: `slow` marker, `conftest.py` fixtures/free-port server, locale pinning,
  the tests that hang or self-skip, local benchmarks, GPU selection (trigger: adding/moving a test file or debugging a
  skipped case).
- `docs/agents/slow-tests.md` — running/extending the weight-heavy `pytest -m slow` suite; one-time weight downloads;
  `--forked`/GPU/shared-:8080 gotchas (trigger: about to run or modify slow tests).
- `docs/agents/playwright.md` — webui test details: Radix close-animation `pointer-events`, `_wait_interactive()`,
  brush-slider `aria-valuemax` (trigger: writing or debugging `test_webui.py`).
- `docs/agents/architecture.md` — request path, model internals, plugins, revisions, multipart forms, display preview
  (trigger: touching `api.py`, `iopaint/model/`, `revision_cache.py` or `plugins/`).
- `docs/agents/frontend.md` — zustand store, `api.ts`, socket.io mount order, Editor mask canvas, shared hooks
  (trigger: working in `web_app/src/` or the backend static/socket.io mounts).
- `docs/agents/i18n.md` — the two language catalogs (`web_app/src/locales/*.json`, `iopaint/locales/*.json`), how to
  add a language (drop one JSON), key conventions, the CLI's `IOPAINT_LOCALE`/`LANG` selection, and the parity tests
  (trigger: adding/editing UI strings, CLI help or error text, or a locale).
- `docs/agents/type-check.md` — new-code-only mypy gate: `python scripts/check_types.py` runs mypy on
  `iopaint/**/*.py` changed vs `origin/main` and fails only on errors anchored to newly added lines (trigger: before
  committing backend Python changes).
- `docs/agents/perf-guards.md` — the perf regressions to avoid plus their benchmark designs, and how
  `benchmarks/run.py` / `harness.py` record, save and compare them (trigger: before implementing a perf benchmark or
  touching `scan_models` / schedulers / ControlNet preprocessors / `--empty-cache-after-inpaint`).
- `docs/agents/dynamic-context.md` — `HDStrategy.DYNAMIC`: per-contour pad from mask geometry, ring complexity as a
  logged/tunable score, the seam fallback, `DynamicContextConfig` / `--dynamic-context`, log fields, `mask_dilate`
  behaviour, the A/B recipe and blind-evaluation pages, the ground-truth padding calibration, and the
  semi-transparent watermark measurements (trigger: touching `helper/dynamic_context.py`, `_dynamic_context_call`, or
  measuring dynamic padding).
- `docs/agents/commit-messages.md` — the house rule's full text: subject tag, evidence-first body shapes, measured
  claims, self-contained comments, the symbol+mechanism criterion (trigger: writing a commit message or PR text).
- `docs/agents/torch-and-env.md` — torch cu126 pins / cuDNN 9.10.2 Pascal ceiling, `environment.yml` vs stale
  `scripts/environment.yaml`, MPS fallback / JIT fuser import order (trigger: touching `requirements.txt` /
  `environment.yml`, setting up an env, or moving statements around `import torch`).
- `docs/agents/web-config.md` — `web_config.py` Gradio wiring: `save_config`'s positional component list,
  `save_btn.click` inputs, `default_configs` move together (trigger: adding a config field or editing `web_config.py`).
- `docs/agents/review-prompts.md` — adversarial-review, test-quality-review, and mutation-testing prompt templates
  (trigger: preparing a code review session or judging test suite quality).
- `scripts/README.md` — what each file under `scripts/` does (`check.sh` health gate, `check_types.py`, conda setup,
  conda-pack packaging, the Playwright/JPEG perf probes) and the traps in the vendored leftovers (trigger: running or
  editing anything under `scripts/`).

## Multi-batch agent tasks

Any task that spans more than one batch/phase must keep a plan file at `<harness-tmp-dir>/<task>-plan.md` (e.g.
`/tmp/opencode/<task>-plan.md`) tracking status, goals, todo, done, open questions, and pitfalls hit. It must **never**
be committed to the repo and must **never** be mentioned in commit messages. Minimal template:

```markdown
# <task> — plan
- Status / goal: <one line each>
- Done / Todo: <bullets>
- Open questions / pitfalls: <bullets> (attach each change's self-verification command and result below)
```
