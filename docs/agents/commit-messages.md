# Commit messages

Long form of the **Commit messages** house rule in AGENTS.md. Trigger: writing a commit message or a PR description.

House rule: **statement, not changelog** — a commit message states what *is*, not what *changed*. The diff already
records the change; the message should read like a small piece of documentation that stays true forever, in the same
statement-of-current-state voice as "Other gotchas" in AGENTS.md. Never write it as a changelog or a debug diary.

- Subject: `[<model>老师]主题` — the bracketed tag is the writing model's own name plus 老师; MiMo wrote
  `[MiMo老师]...` and a DeepSeek-written commit uses `[DeepSeek老师]`. When more than one model contributes, join the
  tags with `&` (e.g. `[MiMo老师&DeepSeek老师]`). The tag marks AI-authored subjects so they stay distinguishable from
  human ones. Keep the repo's CN/EN mix.
- Body = evidence-first facts a future reader needs. Two shapes:
  - fix → root cause (`file:line`) → impact (who hits it, what symptom) → fix (why it is equivalent/safe) →
    measurement (numbers + a re-runnable regression command);
  - feature / CI / docs → current behavior, key trade-offs and supporting evidence (measured numbers, test counts,
    time/memory), and the pitfalls not to undo.
- Every claim is measured: cite the real numbers and their scope (e.g. the fast suite's pass count and wall time, both
  measured in that run); anything not verified is marked `待验证` — never fabricate a result.
- Cut session narrative: CI run IDs, "grabbed a failure / checked frame by frame / walked the call stack", "compared
  with the previous version" phrasing. Those describe the working session, not the code, and go stale the moment they
  are written.
- The message must match the tree: `git show --stat HEAD` before pushing — a multi-path `git add` aborts wholesale when
  one pathspec matches nothing, and that once shipped a message describing files the commit didn't contain.
- Cite only documents the tree actually carries; deleting a doc takes every explicit reference to it along. Old commits
  may still name docs that no longer exist — rewriting already-pushed history (rebase reword + `--force-with-lease`,
  with `git diff <old> HEAD` empty) only ever happens on explicit request.
- The same rule governs comments: yaml/code comments describe current state too, not the debugging history.
- Comments, test docstrings, log strings and UI copy must be **self-contained**: never cite the temporary planning
  document or its IDs (`P0`/`D5`/`M2'`, tier labels such as `T1/T2/T3`, etc.). Those identifiers only exist in the
  uncommitted plan file under the harness temp dir, so a repo reader cannot resolve them. Write the behavior or
  mechanism directly instead.
- Executable criterion for the subject: it must name at least one concrete symbol (class / method / file, e.g.
  `ModelManager`, `_wait_interactive`, `Editor.tsx`) **and** one concrete mechanism noun (e.g. `threading.Lock`,
  `run_in_executor`, `pointer-events`); a subject failing either half is rewritten before committing. Two
  negative → positive pairs:
  - ✗ `[X老师]ModelManager 通过锁机制保证了并发安全性` → ✓ `[X老师]ModelManager 用 threading.Lock 序列化推理，消除共享 scheduler 状态竞态`
  - ✗ `[X老师]修复了 webui 测试不稳定的问题` → ✓ `[X老师]test_webui 在 Radix 关闭动画后等 pointerEvents 恢复再绘图，消除偶发丢笔画`
