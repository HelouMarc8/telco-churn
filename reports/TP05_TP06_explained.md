# TP05 and TP06, step by step

This file is the working journal for TP05 (GitHub Actions and DevSecOps) and TP06 (serving the
model with FastAPI and Docker). For each step it says **what was done, why, and what came out**,
and it answers the questions the two briefs ask. It continues the style of
`TP03_TP04_explained.md`.

Work branch: `TD5` (created from `main`, which already contains TP02–TP04).

Keeping the cake picture from TP03/TP04: TP04 put alarms in the kitchen (tests). **TP05** hires a
neutral inspector (GitHub) who runs the alarms on every proposed recipe change, and also checks
the ingredients for recalls (vulnerable packages) and the counters for lost keys (secrets).
**TP06** puts one chosen cake in a sealed delivery box (a Docker image) with a label saying exactly
which cake it is (model version), and a window (an API) through which anyone can ask "would this
customer leave?".

### Status at a glance

| Item | Status |
|---|---|
| TP04 checks locally (Ruff, format, tests) | Done, all green |
| CI workflow `.github/workflows/ci.yml` | Done: green on PR #2 ([run](https://github.com/HelouMarc8/telco-churn/actions/runs/46893140988)) |
| Regression demo | Done on PR #7: [red](https://github.com/HelouMarc8/telco-churn/actions/runs/46893684284), then [green](https://github.com/HelouMarc8/telco-churn/actions/runs/46893935592) |
| `pip-audit` | Added, runs locally: 0 known vulnerabilities in 127 packages |
| Gitleaks | Wired into CI with a pinned, checksum-verified release, green in CI; local synthetic demo done (detected, then clean) |
| Dependabot | `.github/dependabot.yml` on `main` since PR #2, so active |
| Frozen model for serving | Done: `models:/telco-churn/1` exported, reference probability recorded |
| FastAPI service | Done, all checks pass locally with MLflow stopped |
| Docker image | Built: `telco-churn-api:v1` (`sha256:8b515378…`); contents checked; **container run and `check_api` on port 8001 still to do** |

---

# Part 1 — TP05: GitHub Actions and DevSecOps

## Step 1 — Confirm the TP04 checks work locally

**What.** Created the branch `TD5`, then ran the four commands that CI will repeat:

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

**Result.** `All checks passed!`, `20 files already formatted`, `22 passed, 18 deselected`.

**Why it matters.**
- `--locked` means "use `uv.lock` exactly; fail if it is out of date with `pyproject.toml`". CI must
  install the same versions we tested, not whatever is newest today.
- The lint scope is already fixed in `pyproject.toml` (`include = [pyproject.toml, telco_churn/**,
  tests/**]`), so `ruff check .` checks the same files locally and in CI.
- The 18 "deselected" tests are the TP02 integration tests marked `integration`. They need the real
  CSV (`data/` is not in Git), so they are skipped by default (`addopts = "-m 'not integration'"`).
  The 22 unit tests use the 16 synthetic customers in `tests/conftest.py`: no CSV and no MLflow
  needed, which is exactly what a GitHub runner has.

**Think — "my pre-commit hook passed, why rely on GitHub's checks?"**
The hook runs on *my* machine, only if I installed it, and anyone can skip it with
`git commit --no-verify`. It also runs in my environment, which may have extra files or packages
that are not in Git. GitHub's check runs on a fresh machine, from only what is committed, for
every PR, and everyone on the team sees the same result. It is shared evidence, not a promise.

## Step 2 — Automate the checks in GitHub Actions

**What.** Created `.github/workflows/ci.yml`.

| Part | Choice | Why |
|---|---|---|
| Triggers | `pull_request` to `main`, `push` to `main` | Check every proposed change, and re-check `main` after merge |
| Permissions | `contents: read` | The workflow only reads code; a compromised step can't push or change settings |
| Checkout | `actions/checkout@3d3c42e5…` (v7.0.1), `persist-credentials: false` | A full commit SHA can't be moved later like a tag can; not keeping the token on disk means later steps can't reuse it |
| uv | `astral-sh/setup-uv@2a39bcff…` (v10.4.1), uv `0.13.9`, Python `3.12` | Same uv as on this Mac; Python 3.12 is what `requires-python = "~=3.12.0"` allows |
| Steps | `Sync locked environment` → `Ruff lint` → `Ruff format check` → `Pytest` | Named steps, so a reviewer immediately sees *which* check failed |
| Timeout | 10 min | A hung job doesn't burn the account's free Actions minutes |

The SHAs were looked up with `git ls-remote` against the official repositories, and checked to be
**commit** SHAs (lightweight tags), not tag objects.

Not used on purpose: `pull_request_target` (it runs with the base repository's privileges and
secrets, dangerous when building contributor code) and any repository secret (none is needed).

**Why `ruff format --check` doesn't rewrite files in CI.** CI's job is to *report*, not to fix.
If CI rewrote files, the change would exist only on the runner's throwaway disk, the developer
would never see it, and the committed code would still be unformatted. `--check` prints which
files would change and exits non-zero; the developer runs `ruff format` locally, reviews the diff
and commits it.

**Checkpoint vocabulary (what to point at in the Actions log).**
- **Event**: what triggered it, e.g. `pull_request` (PR opened or updated).
- **Workflow**: `Telco CI` (the YAML file).
- **Runner**: the fresh `ubuntu-latest` virtual machine GitHub lends us.
- **Job**: `Lint, format and tests` (also `Dependency audit (pip-audit)` and
  `Secret scan (Gitleaks)`; jobs run in parallel on separate runners).
- **Step**: e.g. `Pytest (unit tests, synthetic data)`, which runs `pytest -v` so every collected
  test name is printed in the log.

## Step 3 — A red check that catches a real regression

**What.** The chosen regression changes the encoder in `telco_churn/ml_preprocessing.py`:

```diff
-            ("encoder", OneHotEncoder(handle_unknown="ignore")),
+            ("encoder", OneHotEncoder(handle_unknown="error")),
```

It is valid Python and correctly formatted, so Ruff passes. But it breaks a promise of the TP04
contract (rule 5: an unseen category must still give a prediction). With it, a valid batch that
contains `InternetService = "Satellite"` is rejected.

**Local proof (already done).**

```
FAILED tests/test_input_contract.py::test_missing_numeric_and_unseen_category_still_predict
E   ValueError: Found unknown categories ['Satellite'] in column 1 during transform
1 failed, 21 passed
```

After reverting the line: `22 passed`. Ruff stayed green the whole time, which shows *why* we need
tests on top of linting: style checkers can't see broken behaviour.

**On GitHub (done together, step by step).**

1. **Baseline.** Committed all TP05/TP06 work on `TD5` (`969efd8`), pushed, opened PR #2
   `TD5 → main`. All three jobs green:
   [run 46893140988](https://github.com/HelouMarc8/telco-churn/actions/runs/46893140988).
   A push to `TD5` alone started nothing; the PR did, because the workflow listens to
   `pull_request` to `main`. PR #2 was then merged, which also activated Dependabot on `main`.
2. **Dedicated branch.** Since `TD5` was merged, created `tp05-regression` from the new `main`.
3. **Break.** Committed only the one-line regression (`943e366`) and pushed; opened PR #7. The
   pre-commit hook passed (Ruff can't see this bug). Result:
   [run 46893684284](https://github.com/HelouMarc8/telco-churn/actions/runs/46893684284) ❌.
   Gitleaks ✅, pip-audit ✅; in `Lint, format and tests`: checkout, uv, sync, `Ruff lint`,
   `Ruff format check` ✅, then **`Pytest` ❌** with:

   ```
   FAILED tests/test_api.py::test_unseen_category_is_accepted - ValueError: Found unknown categories ['Satellite'] ...
   FAILED tests/test_input_contract.py::test_missing_numeric_and_unseen_category_still_predict
   E   ValueError: Found unknown categories ['Satellite'] in column 1 during transform
   2 failed, 36 passed
   ```

   Reading the traceback: both tests send `InternetService = "Satellite"`; the call goes from our
   `predict` into scikit-learn's `OneHotEncoder.transform`, which with `handle_unknown="error"`
   refuses the unknown value. In production, one new internet offer would make the API return
   errors for those customers.
4. **Repair.** Restored `"ignore"` (`044f458`), ran the tests locally (38 passed), pushed to the
   same PR. Result: [run 46893935592](https://github.com/HelouMarc8/telco-churn/actions/runs/46893935592)
   ✅, the same `Pytest` step passing. Branch left in its fixed state.

Why not `assert False` or broken YAML? Those prove only that CI can fail, not that our tests
protect the model's contract. Also: a red check is *visible* on the PR but doesn't *block* the
merge unless a branch rule marks it as "required" (Settings → Rules → require status checks).

## Step 4A — Audit Python dependencies with pip-audit

**What.** `uv add --dev pip-audit` (version 2.10.1 ended up in the lockfile), then:

```bash
uv sync --locked
uv run --locked pip-audit
```

**Result.** `No known vulnerabilities found`, exit code 0, **127 installed packages audited**
(runtime + dev tools, after the TP06 dependencies were added; 124 before).

**Why this way.**
- It runs *inside* the project's locked environment, so it audits the exact versions we use.
  Running a separately installed `pip-audit` would audit *its own* environment, not ours.
- Scope is honest: it checks what is installed on this platform, including dev tools. It does not
  check every platform-specific wheel listed in `uv.lock`, nor operating-system packages.
- It needs the internet to download advisories. If it can't connect, that's a **scanner error**,
  not a clean result — the step fails rather than going green.
- In CI it is its own job, `Dependency audit (pip-audit)`, with `--desc` so any finding comes with
  its advisory description.

If a finding appears later: write down the package, installed version, advisory ID and fixed
version; try `uv lock --upgrade-package <name>`, review the `uv.lock` diff, rerun the tests. If no
compatible fix exists, document it with a next action. Never hide it to get a green tick.

## Step 4B — Scan for committed secrets with Gitleaks

**What in CI.** A separate job `Secret scan (Gitleaks)` that runs **first, on a clean checkout**,
before any virtual environment or generated file exists:

1. Downloads the official `gitleaks_8.30.1_linux_x64.tar.gz` release.
2. Checks it against SHA-256 `551f6fc8…70eb`, copied from the official
   `gitleaks_8.30.1_checksums.txt` and pinned in the workflow (`sha256sum --check --strict`). If
   someone tampered with the download, the step fails before running it.
3. Runs `gitleaks dir --redact --exit-code 1 --no-banner .` with the **default** rules.
   `--redact` hides the matched text in the log, so the scan itself doesn't leak the secret.

**Scope.** `dir` scans the files in this snapshot only. It does **not** prove the Git history is
clean (an old commit can still contain a key that was later deleted).

**Local demonstration (done together).** Marc downloaded the binary and checked its checksum
(`gitleaks_8.30.1_darwin_arm64.tar.gz: OK`, `./gitleaks version` → `8.30.1`); the rule, the
synthetic file, the scans and the clean-up were then run from the session. Everything happens outside
the project, and the marker is invented, not a real credential. Why `darwin_arm64`: Gitleaks is a
compiled program with one file per operating system and processor; this Mac is Apple Silicon
(`arm64`), while CI downloads `linux_x64` of the **same version** so both use identical rules.

```bash
# 1. install the pinned macOS release and verify the official checksum
mkdir -p ~/tp05-gitleaks && cd ~/tp05-gitleaks
curl -fsSLO https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_darwin_arm64.tar.gz
echo "b40ab0ae55c505963e365f271a8d3846efbc170aa17f2607f13df610a9aeb6a5  gitleaks_8.30.1_darwin_arm64.tar.gz" | shasum -a 256 -c -
tar -xzf gitleaks_8.30.1_darwin_arm64.tar.gz gitleaks

# 2. classroom rule, saved outside the project (extends the default rules)
cat > ~/tp05-gitleaks/tp05-rule.toml <<'EOF'
[extend]
useDefault = true

[[rules]]
id = "tp05-demo-marker"
description = "Synthetic classroom marker"
regex = '''TP05_DEMO_[A-Z0-9]{12}'''
EOF

# 3. synthetic file in a temporary folder -> expect 1 finding, exit code 1
DEMO=$(mktemp -d)
printf 'token=%s%s\n' "TP05_DEMO_" "AB12CD34EF56" > "$DEMO/notes.txt"
./gitleaks dir --config ~/tp05-gitleaks/tp05-rule.toml --redact --exit-code 1 "$DEMO"; echo "exit=$?"

# 4. remove it and rescan -> expect "no leaks found", exit code 0
rm "$DEMO/notes.txt"
./gitleaks dir --config ~/tp05-gitleaks/tp05-rule.toml --redact --exit-code 1 "$DEMO"; echo "exit=$?"

# 5. the same scan CI runs, on the project (default rules)
cd "/Users/marchelou/Documents/ML Ops/TD1/telco-churn"
~/tp05-gitleaks/gitleaks dir --redact --exit-code 1 .
```

Note for step 5: run locally, that scan also sees ignored files (`.venv/`, `mlflow.db`, `.env`…),
so it can report things CI never sees. CI scans a clean checkout of committed files only. To
reproduce exactly what CI sees, the demo scanned an export of the committed files instead
(`git archive HEAD | tar -x -C "$SNAP"`).

**Results (2026-12-02, verbose output, secret redacted).**

| Scan | Output | Exit code |
|---|---|---|
| 3. Synthetic marker present | `RuleID: tp05-demo-marker`, `File: …/notes.txt`, `Line: 1`, `Secret: REDACTED`, `leaks found: 1` | **1** (detected) |
| 4. Marker removed, same folder | `no leaks found` | **0** |
| 5. Committed snapshot of `tp05-regression` @ `767c43d` (59 files, ~4.1 MB), default rules | `no leaks found` | **0** |

The temporary folder was deleted afterwards; nothing from the demo is in the repository. What this
shows: our rule is really used (the finding names `tp05-demo-marker`), `--redact` keeps the value
out of the output, `--exit-code 1` is what turns a CI job red, and removing the file makes the
*snapshot* clean (which is exactly why it says nothing about history; see below).

**Think — why is deleting an exposed key from the files not enough?** Once a key has been
committed or pushed, assume it has been copied: it is still in earlier commits, in forks and
clones, and possibly in CI logs or caches. Deleting it from today's snapshot hides it from the
scanner but not from an attacker. The fix is to **revoke or rotate** the key at its provider first,
then clean up (and, if needed, rewrite history).

## Step 5 — Dependabot

**What.** `.github/dependabot.yml` asks for weekly **version updates** for two ecosystems:

- `uv` at `/` (where `pyproject.toml` and `uv.lock` live): Python packages.
- `github-actions` at `/`: Dependabot looks in `.github/workflows/` and can bump the pinned SHAs
  (it keeps the `# v7.0.1` comment in sync).

These are *version updates*. *Dependabot alerts / security updates* are a separate feature,
switched on in the repository's security settings. The config only takes effect once it is on the
default branch (`main`), so after merging `TD5`.

**How I would review one Dependabot PR**, e.g. "Bump scikit-learn from 1.9.1 to 1.10.0":
1. Read the release notes / changelog for breaking changes and deprecations.
2. Read the diff: only the expected package lines in `pyproject.toml`/`uv.lock` should change. A
   surprise new transitive dependency deserves a look.
3. Check the CI result on the PR: Ruff, the 38 unit tests, pip-audit and Gitleaks must all be green.
4. **ML-specific:** scikit-learn, pandas, numpy and joblib affect the *saved model*. A model pickled
   with sklearn 1.9.1 is not guaranteed to load or behave the same under 1.10. So before merging,
   rebuild the serving bundle and run `check_api` against the reference probability (TP06), or
   retrain and re-register a new version. Unit tests alone retrain a tiny model and can't catch this.
5. Merge by hand. No auto-merge, no extra tokens.

## Step 6 — Evidence

Written to `reports/tp05_summary.md`, with the three run links above.

---

# Part 2 — TP06: Serve the model with FastAPI and Docker

## Step 1 — Freeze the model for serving

**Which model.** From `reports/tp03_handover.json`: registered model `telco-churn`, **version 1**,
source run `973f0bca88fc43bc904e8842c698e118` (`logistic-C1`), trained at commit `0aec61f`. The
alias `candidate` currently points to it, but an alias can move, so the export uses the numbered
URI `models:/telco-churn/1`.

**What.** New script `telco_churn/export_serving.py`. With the MLflow server running:

```bash
uv run mlflow server --host 127.0.0.1 --port 5001 \
  --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts   # terminal 1
uv run python -m telco_churn.export_serving                                        # terminal 2
```

It:
1. Asks the registry for version 1 and its source run (for the threshold and provenance tags).
2. Loads the complete fitted Pipeline with `mlflow.sklearn.load_model("models:/telco-churn/1")`.
3. Saves it with joblib to `artifacts/serving/pipeline.joblib`.
4. Writes `artifacts/serving/model_info.json`: model name, version, URI, run ID, Git commit, data
   hash, threshold, feature list, `classes_`, the index of class 1, the **SHA-256 of the joblib
   file**, and the Python/sklearn/pandas/joblib versions used.
5. Reloads the joblib file and computes the reference prediction for `examples/customer.json`
   with the TP02 inference code (`telco_churn.prediction.predict`), saved to
   `reports/tp06_reference.json`.

**Result.**

| Field | Value |
|---|---|
| Model | `models:/telco-churn/1`, run `973f0bca88fc43bc904e8842c698e118` |
| `classes_` | `[0, 1]` → class 1 is column **1** (checked, not assumed) |
| Reference `churn_probability` | **0.6526876524799367** (prediction 1 at threshold 0.5) |
| `pipeline.joblib` SHA-256 | `dfd33140…eef7e3` |
| Exported with | Python 3.12.10, scikit-learn 1.9.1, pandas 3.1.0, joblib 1.6.0 |

The model's own MLflow metadata says it was trained with Python 3.12.10 and scikit-learn 1.9.1,
so the serving environment matches (lockfile keeps sklearn 1.9.1; Docker base is Python 3.12.10).

**Why not commit the model?** `artifacts/` is now in `.gitignore`: binaries don't belong in normal
Git history, and the export command above rebuilds the bundle from the registry. Small, readable
evidence (`reports/tp06_reference.json`) *is* committed. Note: joblib/pickle files run code when
loaded, so only load ones you produced or trust; serialization doesn't make a model safe.

## Step 2 — The FastAPI service

**Dependencies.** `uv add fastapi uvicorn` → runtime dependencies (`fastapi>=0.165.0`,
`uvicorn>=0.54.0`). `uv add --dev httpx2` → test-only, needed by FastAPI's `TestClient` (Starlette
warned that plain `httpx` is deprecated for this, so I used `httpx2`).

**What.** `telco_churn/api.py`:

- **`CustomerRequest`**: exactly the six raw TP02 fields, all **required**, `extra="forbid"`
  (so `Churn` or `customerID` in the body is rejected, not silently ignored).

  | Field | Rule |
  |---|---|
  | `tenure` | integer ≥ 0 |
  | `MonthlyCharges` | number ≥ 0, finite |
  | `TotalCharges` | number ≥ 0, finite, **or explicit `null`** (the TP02 median imputer handles it) |
  | `Contract`, `InternetService`, `PaymentMethod` | non-empty strings (unseen values are allowed, as in the TP04 contract) |

- **Lifespan handler** (runs once at startup): reads the folder from `TELCO_SERVING_DIR` (default
  `<project>/artifacts/serving`), checks both files exist, checks the joblib file's SHA-256 against
  `model_info.json`, loads the pipeline, checks its feature names, finds the column of class 1.
  Anything wrong → a clear `ERROR` log and **startup fails** (the server exits instead of running
  without a model). It never trains, and never contacts MLflow.
- **`GET /health`** → `{"status":"ok","model_name":"telco-churn","model_version":"1","source_run_id":"973f0bca…"}`.
- **`POST /predict`** → builds a one-row DataFrame in the TP02 column order and dtypes (`int64`,
  `float64`, `float64`, then pandas `str` like the training data), calls `predict_proba`, takes the
  class-1 column and returns a plain Python `float` plus the version.

**Tests (run in CI, no real model).** `tests/test_api.py` builds a tiny serving bundle from the
synthetic fixture pipeline in a temporary folder and checks: health and version; prediction equals
the direct pipeline result; `TotalCharges: null` works; an unseen category works; each missing
field → 422 naming that field; negative numbers, text instead of a number, empty strings, extra
`Churn`/`customerID` → 422; missing artifact and tampered artifact → startup fails. With the
cleanup below, **38 unit tests pass**, so TP05's CI stays green without MLflow or the real artifact.

**Test cleanup.** Once the API tests were in, some older tests were removed because they repeated
another test or checked a library or a file rather than our code:

| Removed | File | Why it wasn't useful |
|---|---|---|
| `test_missing_required_feature_is_rejected` | `test_input_contract.py` | Same check as `test_each_required_feature_is_named_when_missing`, which covers all six columns including `Contract` |
| `test_reloaded_artifact_is_the_complete_pipeline` | `test_persistence.py` | Same save/reload comparison as `test_reload_preserves_predictions`; its one extra assertion (`named_steps`) was moved there |
| `test_missing_required_feature_raises` (6 cases) | `test_reliability.py` | Repeats the unit-test column check on the real model; the check lives in `prepare_input`, not in the model |
| `test_malformed_total_charges_fails_visibly` | `test_reliability.py` | Repeats the unit test `test_malformed_numeric_text_is_rejected_not_imputed` |
| `test_pipeline_itself_also_rejects_missing_column` | `test_reliability.py` | Tests scikit-learn's behaviour, not ours |
| `test_reference_batch_has_no_labels` | `test_reliability.py` | Checks a static CSV's header; can't catch a code regression |
| `test_inference_code_never_fits` | `test_reliability.py` | Searches the source text for `.fit(`: easily fooled, and `test_predict_does_not_change_learned_state` checks the real behaviour |

Result: 38 unit tests (was 40) and 8 integration tests (was 18), all passing. The TP05 regression is
still caught, now by two tests instead of one (the TP04 contract test and the API's
unseen-category test).

## Step 3 — Check the API contract

**What.** `examples/customer.json` (the brief's synthetic customer) and
`examples/customer_missing_contract.json` (same, without `Contract`). New script
`telco_churn/check_api.py` runs the three checks against any URL, so the **same** check is used for
the local process and for the container:

```bash
uv run --locked uvicorn telco_churn.api:app --host 127.0.0.1 --port 8000     # terminal 1
uv run --locked python -m telco_churn.check_api --url http://127.0.0.1:8000  # terminal 2
```

**Result (run with the MLflow server stopped).**

```
GET /health -> 200 {'status': 'ok', 'model_name': 'telco-churn', 'model_version': '1', ...}
POST /predict -> 200 {'churn_probability': 0.6526876524799367, 'churn_prediction': 1, ...}
reference=0.6526876524799367 api=0.6526876524799367 |diff|=0.000e+00 tolerance=1e-06
POST /predict without Contract -> 422 {'detail': [{'type': 'missing', 'loc': ['body', 'Contract'], 'msg': 'Field required', ...}]}
PASS x7
```

and with `curl -i`: `HTTP/1.1 422 Unprocessable Entity` with the same body.

**Think — why is "healthy" or "HTTP 200" not proof that the right model is packaged?** A 200 only
says the process is up and *a* model answered with a well-formed number. Version 2, an old TP02
model, a model trained on a different split, or a pipeline that reads the wrong probability column
would all return 200 with a plausible value. The evidence is: the version and run ID from the
manifest, the file hash checked at startup, and a prediction that equals the reference computed
directly from `models:/telco-churn/1` for the same input (here, difference 0).

## Step 4 — Docker image

**What.**

`Dockerfile`:
- Base `python:3.12.10-slim-bookworm`, pinned by tag **and digest**: same Python patch version the
  model was trained with.
- uv copied from `ghcr.io/astral-sh/uv:0.13.9`, also pinned by digest (same uv as on this Mac).
- `uv sync --locked --no-dev --no-install-project` first with only `pyproject.toml` + `uv.lock`
  (that layer is cached while dependencies don't change), then the package source and
  `uv sync --locked --no-dev --no-editable`. No pytest, Ruff, pip-audit in the image.
- `COPY artifacts/serving/pipeline.joblib artifacts/serving/model_info.json` → the model is
  **inside** the image; no host folder needs to be mounted.
- `ENV TELCO_SERVING_DIR=/app/artifacts/serving`: the path is fixed in the image, not dependent on
  where someone ran a script.
- Runs as a non-root user (`appuser`, uid 10001); the files it reads are world-readable.
- `CMD … uvicorn telco_churn.api:app --host 0.0.0.0 --port 8000`.

`.dockerignore` works as an allowlist: ignore everything (`*`), then let in only `pyproject.toml`,
`uv.lock`, `README.md` (flit needs it), `telco_churn/*.py` and the two serving files. So `.git/`,
`.venv/`, `.env`, caches, `data/`, `mlflow.db` and `mlartifacts/` can never end up in the image.

**Verified without Docker first.** Docker wasn't installed at first, so I reproduced the image's steps
in a scratch folder: copied only the files the Dockerfile copies, ran the same two `uv sync`
commands (clean venv, no dev tools), started Uvicorn from it on port 8001 with the same
`TELCO_SERVING_DIR`, and ran `check_api`: **7/7 PASS, difference 0**. This catches wrong paths, a
missing file or a missing dependency; it doesn't replace building and running the real Linux image.

**Real build (done).** After installing Docker Desktop, `docker` was "not found" in the terminal:
the installer puts the command in `~/.docker/bin` and adds it to `PATH` in `~/.zprofile`, which is
only read when a terminal starts. `source ~/.zprofile` (or a new terminal) fixed it. Then
`docker build -t telco-churn-api:v1 .` completed in 3 min 14 s:

| Check | Result |
|---|---|
| Image ID | `sha256:8b5153780db8876b5a36a5970ff5a18dc521769a288982dd77d938f7d7bf64a9` |
| Platform / size | `linux/arm64`, 1.41 GB (mostly MLflow, a runtime dependency of the package) |
| User | `appuser` (non-root) |
| Model files | `pipeline.joblib`, `model_info.json` in `/app/artifacts/serving`, world-readable |
| Versions | Python 3.12.10, scikit-learn 1.9.1, as in training |
| Dev tools | absent (`import pytest` fails) |

An image is a package, not a running program: `docker build` starts nothing. `docker run` creates a
container from it, and the container runs the Dockerfile's `CMD` (Uvicorn). The local server from
Step 2 used the Mac's `.venv` and `artifacts/`; only a run of the container proves that what we
ship works on its own.

**Still to do: the container run and checks:**

```bash
docker run --rm --name telco-tp06 -p 127.0.0.1:8001:8000 telco-churn-api:v1    # terminal 1
uv run --locked python -m telco_churn.check_api --url http://127.0.0.1:8001     # terminal 2
```

**Why `0.0.0.0` inside but `127.0.0.1` outside?** Inside the container, `127.0.0.1` means "only
the container itself". Docker forwards traffic from the host into the container's network
interface, not its loopback, so Uvicorn must listen on all container interfaces (`0.0.0.0`) to
receive it. On the host side, `-p 127.0.0.1:8001:8000` publishes the port **only on the Mac's
loopback**, so other machines on the Wi-Fi can't reach the API. Two different "localhosts",
two different jobs.

## Step 5 — Handover

`reports/tp06_summary.md` holds the evidence table; the README has a new "Serving (TP06)" section
with prerequisites and rebuild/run commands. TP05's checks still pass after all TP06 changes:
Ruff clean, 38 unit tests pass, pip-audit clean, pre-commit clean, and the 8 integration tests on
the real CSV still pass.

**Optional Trivy scan** (not graded, needs Docker and Trivy):
`trivy image --scanners vuln telco-churn-api:v1`. Findings in Debian packages (`libssl`, `zlib`…)
come from the base image → fix by moving to a newer patched `python:3.12.x-slim` digest; findings
in Python packages → `uv lock --upgrade-package`, as in TP05. Either way, rebuild and rerun
`check_api` and the tests, and remember a Python upgrade also needs the model compatibility check.

---

## Files added or changed on `TD5`

| File | Purpose |
|---|---|
| `.github/workflows/ci.yml` | CI: lint, format, tests, pip-audit, Gitleaks |
| `.github/dependabot.yml` | Weekly version updates for uv and GitHub Actions |
| `pyproject.toml`, `uv.lock` | + `fastapi`, `uvicorn` (runtime); + `pip-audit`, `httpx2` (dev) |
| `telco_churn/export_serving.py` | Freeze `models:/telco-churn/1` + manifest + reference |
| `telco_churn/api.py` | FastAPI service |
| `telco_churn/check_api.py` | Contract check against a running API |
| `tests/test_api.py` | 18 API tests on synthetic data |
| `examples/customer.json`, `examples/customer_missing_contract.json` | Requests used for every check |
| `reports/tp06_reference.json` | Direct reference prediction for the example |
| `Dockerfile`, `.dockerignore` | Container image |
| `.gitignore` | + `/artifacts/` |
| `README.md` | CI and serving sections |
| `reports/tp05_summary.md`, `reports/tp06_summary.md`, this file | Reports |
