# TP05 Summary — GitHub Actions and DevSecOps

Branch `TD5`. Detailed walkthrough: `reports/TP05_TP06_explained.md`.

## Reproducible CI

| Item | Value |
|---|---|
| Workflow | `.github/workflows/ci.yml` (`Telco CI`) |
| Triggers | `pull_request` to `main`, `push` to `main` |
| Permissions | `contents: read`; no secrets; checkout with `persist-credentials: false` |
| Actions (pinned by commit SHA) | `actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1` (v7.0.1), `astral-sh/setup-uv@2a39bcff78b189a5800d31cfcf0205c7a3e8381e` (v10.4.1) |
| Toolchain | uv 0.13.9, Python 3.12 (`requires-python ~=3.12.0`) on `ubuntu-latest` |
| Jobs | `Secret scan (Gitleaks)`, `Lint, format and tests`, `Dependency audit (pip-audit)` |
| Quality steps | `uv sync --locked`, `ruff check .`, `ruff format --check .`, `pytest -v` |

Local result of the same commands: Ruff clean, 24 files formatted, **38 passed, 8 deselected**
(integration tests needing the real CSV are excluded by the `integration` marker).

Successful Actions run: _link to add after pushing `TD5` and opening the PR_.

## Regression

Change: in `build_pipeline`, `OneHotEncoder(handle_unknown="ignore")` →
`OneHotEncoder(handle_unknown="error")`. Ruff still passes, but
`tests/test_input_contract.py::test_missing_numeric_and_unseen_category_still_predict` fails with
`ValueError: Found unknown categories ['Satellite'] in column 1 during transform`: a valid batch
containing an unseen category is now rejected, breaking TP04 contract rule 5. Restoring `"ignore"`
makes the suite pass again. Reproduced locally before TP06 (1 failed / 21 passed, then 22 passed); with the TP06 API tests the same change fails 2 tests (also `tests/test_api.py::test_unseen_category_is_accepted`), then 38 pass.

| Run | Link |
|---|---|
| Failed (regression) | _to add_ |
| Repaired | _to add_ |

## Dependency audit

`pip-audit` 2.10.1 added to the `dev` group; runs as `uv run --locked pip-audit --desc` in its own
job, inside the locked project environment.

Outcome (2026-12-02, local, same lockfile): **No known vulnerabilities found**, exit code 0,
127 installed packages audited (runtime and dev tools). Disposition: none required.
Scope: installed environment on the audited platform only; not every platform-specific wheel in
`uv.lock`, not OS packages.

## Secret scan

Gitleaks **8.30.1** CLI, official `linux_x64` release, SHA-256
`551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb` verified from the release's
`checksums.txt` and pinned in the workflow. Command: `gitleaks dir --redact --exit-code 1 .`,
default rules, separate job on a clean checkout before any environment is created.
Scope: the checked-out file snapshot only, not Git history.

CI result: _to add after the first run_.
Synthetic detection/cleanup demo (`TP05_DEMO_` rule kept outside the project): _to run locally;
exact commands in `TP05_TP06_explained.md`, Step 4B_.

## Dependabot

`.github/dependabot.yml`: weekly version updates for `uv` (directory `/`, `pyproject.toml` +
`uv.lock`) and `github-actions` (directory `/`). Active once merged into `main`.

Review procedure for an update PR: read the release notes; check that the diff only touches the
expected package lines; require green CI (Ruff, tests, pip-audit, Gitleaks); for packages that
affect the saved model (scikit-learn, pandas, numpy, joblib), additionally rebuild the TP06 serving
bundle and compare `check_api` with the reference probability, or retrain and register a new
version; merge manually, no auto-merge.

## Status

| Check | Status |
|---|---|
| Ruff lint / format | Pass (local) |
| Unit tests | Pass, 38 (local) |
| pip-audit | Pass, no advisories (local) |
| Gitleaks | Configured; first CI run pending |
| GitHub runs and links | Pending push |
