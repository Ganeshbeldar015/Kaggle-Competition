# Repository Git Workflow Rule (This Repo Only)

These instructions apply **only** to this repository (`D:\WorkSpace\Kaggle` -> `https://github.com/Ganeshbeldar015/Kaggle-Competition.git`). Do not apply them globally or to other repositories.

## Commit & Push After Every Change
- After every completed change in this folder, commit the change and push it to GitHub (`origin`, branch `main`).
- Keep commits **section-wise** (group related changes by competition/component, e.g., `feat(santa-2026): ...`, `feat(squares): ...`, `docs(squares): ...`, `chore(repo): ...`) instead of mixing unrelated sections into one commit.
- Before staging, inspect `git status` and `git diff` to ensure no secrets (`kaggle.json`, `access_token`, `.env`), competition data, submissions, kernel outputs, logs, or vendored/downloaded bundles are staged.
- Never force-push or commit directly ignored artifacts.
