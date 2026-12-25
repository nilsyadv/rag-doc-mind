---
name: dev-workflow
description: Working rules for changing the DocMind repo - one requested step at a time, one branch per change, checks before commit, plain commit messages. Use before writing or editing any file, creating a branch, committing, or opening a PR in this project.
---

# Dev workflow

The user drives development. Each step is small, reviewed, and on its own branch.

## 1. Scope

- Do only the step the user asked for. Do not start the next one.
- If the step is unclear in a way that changes the result, ask one question before editing.
- Many files are empty placeholders. Fill only the files the current step needs.
- If you notice other work worth doing, mention it in one line and leave it.

## 2. Branch

- Never edit on `main`. Start each change from an up-to-date `main`:

  ```bash
  git switch main
  git switch -c <type>/<short-topic>
  ```

- Types: `feat`, `fix`, `chore`, `docs`, `test`, `refactor`. Example: `feat/pdf-loader`.
- If there are uncommitted changes, stop and ask. Do not stash or discard them.
- If a step depends on a branch that is not merged yet, say so and ask which base to use.

## 3. Implement

- Follow the rules and layout in `CLAUDE.md`.
- New behavior comes with tests in the same change. A bug fix starts with a failing test.
- Ask before adding a dependency, and say why it is needed.

## 4. Check

Run the checks that exist for what changed, and report failures as they are:

```bash
make lint
make typecheck
make test
```

The `Makefile` and `pyproject.toml` start empty. Until a target exists, say the check was not run.

## 5. Commit

- Commit only when the user asks. Push only when the user asks.
- Use Conventional Commits: `type(scope): summary`, imperative, 72 characters or fewer.
- One logical change per commit.
- Do not add Claude's name, a `Co-Authored-By` line, or a "Generated with" line to commits or PRs.
- Review `git status` before staging. Never commit `.env`, secrets, or anything under `data/`.

## 6. Finish

Report what changed, which checks ran and their result, the branch name, and whether it is committed. Suggest the next step in one line, then wait.
