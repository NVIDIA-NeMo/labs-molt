# Molt — working rules for AI assistants

## Code standards (hard rules, not preferences)

The priority order is explicit: **human readability comes first; coding-agent
traceability is the minimum gate.** A human should understand code in one pass,
and an agent must be able to trace a feature from CLI flag to executed branch,
tensor/record, metric, and test without reconstructing hidden control flow.

1. Over-complex or hard-to-follow code is a **bug**, not a style issue.
2. Reduce complexity and line count — prefer deleting code over adding it.
3. No over-encapsulation: a helper needs 3+ real call sites AND nontrivial
   logic; never wrap trivial code or add classes/files for one call site.
4. Do NOT remove features, performance knobs, or observability in the name
   of simplicity — knobs default ON stay ON.
5. A "bug" that cannot trigger under the shipped recipes is not worth fixing.

Details: `.agents/skills/simplicity-first` (invoke before any code change).

## Comments

Write the "why", cleanly, for an external reader. There is no fixed length: as
many lines as the reason takes, and no more. No job ids, commit hashes,
single-run metrics, or internal cluster paths; keep upstream issue/PR links.

## Layout

Skills live once in `.agents/skills/<name>/SKILL.md`, the cross-tool location Codex, Cursor and
Gemini CLI read directly; `.claude/skills` (Claude Code) and `.codex/skills` (older Codex, Cursor)
are symlinks to that directory, and `CLAUDE.md` is a symlink to this file. A new skill is just its
directory under `.agents/skills/`.

## Docs

Feature docs are the Markdown pages in `docs/guide/pages/`. Read the page for the area you are
changing, and update it in the same change when the behavior it describes moves.
Do not read the rest of `docs/`. The site shell (HTML, CSS, JS, blog) has nothing to do with code
work, and `cli-rl.md`, `cli-sft.md`, and `api-agents.md` are generated from the source and only
repeat it. `.ignore` keeps both out of ripgrep searches. After changing a CLI flag or
`molt.agents`, run `python docs/guide/build_reference.py`.

## Workflow

- Reviews report findings only; fixes ship as one minimal diff per issue
  after approval.
- Verify with `python -m compileall -q molt examples/python tests` and
  `python -m pytest -q`; shell scripts with `bash -n`.
- Train–inference consistency work (bitwise rollout vs. trainer logprobs, mismatch
  debugging, aligned kernels): `.agents/skills/train-inference-consistency`.
