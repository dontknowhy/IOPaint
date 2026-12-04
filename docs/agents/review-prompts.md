# Review prompt templates

Documentation only — these are templates for a human to paste into a *separate* review session. They do not change
any workflow in this repo. Language of the templates: match the review session's own convention (CN/EN both fine, per
the repo's mix rule).

## 1. Adversarial review

```
You are reviewing the diff <range or PR>. Assume the author is competent but the diff hides exactly three defects:
one P0 (correctness — wrong result, crash, data loss), one P1 performance regression, one P1 concurrency / edge-case
bug. Hunt for them. Rules:
- Cite every finding as file:line and explain the concrete failing scenario (inputs/state that trigger it).
- If after genuine effort you cannot find a defect in a category, say so explicitly: "P0: none found — searched
  <what you checked>". Never invent a defect to satisfy the quota, and never soften a real finding because the quota
  was already filled.
- Rank by blast radius, not by how easy the fix is.
Do not comment on style; the fast suite and lint already cover that.
```

## 2. Test quality review

```
You are reviewing only the tests in the diff. Flag exactly these five smells, each with file:line and a one-line
reason:
1. No-assertion tests (setup + call, nothing checked — including "asserts" that only check `is not None`).
2. Over-mocking (mocking the unit under test's collaborators so thoroughly the test passes against a broken
   implementation — name what SHOULD have been real).
3. Test that copies the implementation (same expression on both sides of the assert; a rewrite of the algorithm
   inside the test).
4. Happy-path-only coverage (no error branch, no boundary value, no empty/degenerate input).
5. `raises(...)` without matching the exception message/type detail (a `raises(ValueError)` that would also pass on
   an unrelated ValueError raised deeper).
For each smell found: the minimal change that fixes it. If a category has no instances, say "none found".
```

## 3. Mutation testing (how to run it, and the "surviving mutant = false coverage" rule)

Mutation testing is a *local investigation tool*, not a gate here (pinned in `requirements-dev.txt` /
`environment.yml` as a dev dependency, but **not** wired into CI or `scripts/check.sh`). `mutmut` 3.x reads its
config from `[tool.mutmut]` in `pyproject.toml` at import time — there is no `--paths-to-mutate` CLI flag any
more, so switch the target by editing `only_mutate` there:

```bash
mutmut run                    # baseline + every mutant (writes to gitignored mutants/)
mutmut results                # list surviving mutants
mutmut show <id>              # inspect one survivor
rm -rf mutants                # scratch dir; safe to delete at any time
```

Measured baselines (both `-m "not slow"`, one 8-core machine; helper.py 2026-10, api.py 2026-12-03):

- `only_mutate = ["iopaint/helper.py"]`: 662 mutants in **70 s** (9.5 mutations/s), 517 killed / 143 survived /
  2 timeout → **78.1 % kill rate — helper.py's score, not a repo-wide number**. Survivors cluster in `adjust_mask`
  (29), `only_keep_largest_contour` (20), `download_model` (14), `gen_frontend_mask` (12) — image-path and
  network-path code where tests assert the happy path only.
- `only_mutate = ["iopaint/api.py"]` (current target): 1766 mutants in **~7 min wall** (5 min 44 s mutation phase at
  5.14 mutations/s; generation 18 s + stats 38 s), 1535 killed / 231 survived / 0 timeout → **86.9 % kill rate**.
  Survivors cluster in `api_export` (62), `_media_type_for_ext` (32), `api_run_plugin_gen_mask` (17), `_read_media_file`
  (15), `_diffuser_callback` (12), `api_geninfo` (12), `api_save_image` (11), `_torch_major_minor` (10) —
  export/format and plugin-mask paths, where the suite asserts status codes but not the encoded bytes or the emitted
  events. `_read_media_file`/`api_geninfo` (the media-reference endpoint, added after the 2026-10 baseline) are new
  survivors: its tests check the response, not that the referenced media actually reaches decode. The two rates are
  not comparable across files: each mutant's chance of being killed depends on how much surrounding plumbing the suite
  happens to touch.

One hard-won config constraint and one now-fixed isolation pitfall, both explained in comments
(`pyproject.toml` / the test file) — do not "simplify" either away:

- **`only_mutate` must point at a file whose functions are undecorated.** mutmut 3.8 skips every function carrying
  a decorator (except a bare `@staticmethod`/`@classmethod`), see the `FunctionDef` branch in
  `mutmut/mutation/file_mutation.py`. `iopaint/schema.py` is nearly all `@property`/`@computed_field`/
  `@model_validator`, so it yields **0 usable mutants** and the run aborts with "could not find any test case for
  any mutant". `iopaint/helper.py` (26 top-level plain functions) works, and so does `iopaint/api.py`: its only
  decorated members are the two `@app.middleware` and two `@app.exception_handler` class-level wrappers, while every
  route method registered through `add_api_route` and the bare `@staticmethod _validate_rect` are mutated.
- **`source_paths` must include `scripts`.** `test_check_types.py` imports `scripts.check_types`, and mutmut copies
  only `source_paths` into `mutants/`; with `source_paths = ["iopaint"]` collection dies with
  `ModuleNotFoundError: No module named 'scripts'` and the whole run exits during stats — measured
  `failed to collect stats. runner returned 1`.
- **The `importlib.reload(runtime)` pollution is fixed — background only, no deselect remains.** reload shares the
  module dict but rebuilds the classes inside it, so `list_gpus()` returned instances of a *new* `GpuInfo` while the
  test module's top-level import still held the old one; frozen-dataclass `__eq__` compares `other.__class__ is
  self.__class__` first, so two visually identical `GpuInfo(0, "FakeGPU", 0)` compared unequal (measured: putting
  that test ahead of the rest of the file gave `1 failed, 21 passed`, then `3 passed` after the fix — the file then
  carried 22 tests; 24 as of 2026-12-03). Normal `pytest` never tripped it because the test sat last in its file;
  mutmut's set-ordered subsets could put it first, hence the old `--deselect`. The file now carries an autouse
  `_restore_runtime_module` fixture that snapshots
  `iopaint.runtime.__dict__` on setup and writes it back on teardown, so state cannot leak whatever the order, and
  `pyproject.toml` has no deselect any more (re-measured 2026-10 with the helper.py target: `mutmut run` still
  662 mutants / 517 killed / 143 survived / 2 timeout — identical to the baseline above).

Judgment rule: **a surviving mutant is a test that claims coverage it does not deliver.** For each survivor, decide:

- The mutant is *equivalent* (behavior genuinely unchanged, e.g. `x + 0`)? → note it and move on.
- The mutant changes behavior no test notices? → that is a real gap; write the missing assertion, then re-run to see
  the mutant die.

Do not "fix" a survivor by deleting the mutant or skipping the test; fix it by making an assertion that distinguishes
the mutant from the original. Report: total mutants, killed, survived, equivalent, and the 3 highest-value new
assertions the survivors suggested.
