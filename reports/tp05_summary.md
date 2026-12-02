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

Successful Actions run (event `pull_request`, PR #2 `TD5 → main`, commit `969efd8`, all three
jobs green): https://github.com/HelouMarc8/telco-churn/actions/runs/46893140988

## Regression

Dedicated branch `tp05-regression`, PR #7 (https://github.com/HelouMarc8/telco-churn/pull/7).

Change (commit `943e366`): in `build_pipeline`, `OneHotEncoder(handle_unknown="ignore")` →
`OneHotEncoder(handle_unknown="error")`. The code is valid and formatted, so pre-commit, `Ruff lint`
and `Ruff format check` stay green; only the `Pytest` step fails, with 2 failed / 36 passed:
`tests/test_input_contract.py::test_missing_numeric_and_unseen_category_still_predict` and
`tests/test_api.py::test_unseen_category_is_accepted`, both raising
`ValueError: Found unknown categories ['Satellite'] in column 1 during transform`.

Cause: the encoder now rejects categories not seen during training instead of encoding them as
zeros, so a valid customer with a new `InternetService` value gets an error instead of a
prediction, breaking TP04 contract rule 5. Fix (commit `044f458`): restore
`handle_unknown="ignore"`; the same check passes again (38 passed). The branch is left fixed.

| Run | Commit | Result | Link |
|---|---|---|---|
| Regression | `943e366` | ❌ `Lint, format and tests` → `Pytest` failed (Gitleaks and pip-audit ✅) | https://github.com/HelouMarc8/telco-churn/actions/runs/46893684284 |
| Repaired | `044f458` | ✅ all jobs | https://github.com/HelouMarc8/telco-churn/actions/runs/46893935592 |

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

CI result: `Scan checked-out files for secrets` passed (no leaks) in runs 46893140988,
46893684284 and 46893935592.
Synthetic detection/cleanup demo (Gitleaks 8.30.1 `darwin_arm64`, checksum `OK`; rule
`tp05-demo-marker` in `~/tp05-gitleaks/tp05-rule.toml`, extending the defaults, outside the
project; synthetic file in a `mktemp -d` folder):

| Scan | Result | Exit |
|---|---|---|
| Marker present | `RuleID: tp05-demo-marker`, `notes.txt` line 1, `Secret: REDACTED`, `leaks found: 1` | 1 |
| Marker removed | `no leaks found` | 0 |
| Committed snapshot (`git archive` of `767c43d`, 59 files), default rules | `no leaks found` | 0 |

Temporary folder deleted; no fixture committed. Removing an exposed credential from the snapshot
is not enough: it stays in earlier commits, clones and logs, so it must be revoked or rotated.

## Dependabot

`.github/dependabot.yml`: weekly version updates for `uv` (directory `/`, `pyproject.toml` +
`uv.lock`) and `github-actions` (directory `/`). On `main` since PR #2 was merged, so version
updates are now active.

Review procedure for an update PR: read the release notes; check that the diff only touches the
expected package lines; require green CI (Ruff, tests, pip-audit, Gitleaks); for packages that
affect the saved model (scikit-learn, pandas, numpy, joblib), additionally rebuild the TP06 serving
bundle and compare `check_api` with the reference probability, or retrain and register a new
version; merge manually, no auto-merge.

## Status

| Check | Status |
|---|---|
| Ruff lint / format | Pass (local and CI) |
| Unit tests | Pass, 38 (local and CI); failed on purpose in the regression run, then repaired |
| pip-audit | Pass, no advisories (local and CI) |
| Gitleaks CI scan | Pass, no leaks |
| Gitleaks synthetic demo | Done: detected (exit 1), then clean after removal (exit 0) |
