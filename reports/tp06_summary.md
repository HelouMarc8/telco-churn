# TP06 Summary — Serving the Telco Churn model with FastAPI and Docker

Branch `TD5`. Detailed walkthrough: `reports/TP05_TP06_explained.md`.

## Model provenance

| Item | Value |
|---|---|
| Registered model / version | `telco-churn` / **1** (`models:/telco-churn/1`, alias `candidate` resolved to 1) |
| Source run | `973f0bca88fc43bc904e8842c698e118` (`logistic-C1`), Git commit `0aec61f` |
| Training environment | Python 3.12.10, scikit-learn 1.9.1 (from the model's `MLmodel`) |
| Export command | `uv run python -m telco_churn.export_serving` (MLflow server on `127.0.0.1:5001`) |
| Serving bundle | `artifacts/serving/pipeline.joblib` (SHA-256 `dfd3314043685dc67cbd647028c3cc1a71c76a146bc41d57cf792679a6eef7e3`), `artifacts/serving/model_info.json`; not committed (`.gitignore`), rebuilt by the command above |
| Positive class | `classes_ = [0, 1]`, class 1 at column index 1 |

## API contract

`telco_churn/api.py`; model loaded once at startup from `TELCO_SERVING_DIR`, hash checked against
the manifest; no MLflow access, no fitting.

| Check | Result |
|---|---|
| Request | `examples/customer.json` (tenure 12, MonthlyCharges 69.9, TotalCharges 820.0, Month-to-month, Fiber optic, Electronic check) |
| `GET /health` | 200 `{"status":"ok","model_name":"telco-churn","model_version":"1","source_run_id":"973f0bca88fc43bc904e8842c698e118"}` |
| `POST /predict` | 200 `{"churn_probability":0.6526876524799367,"churn_prediction":1,"threshold":0.5,"model_name":"telco-churn","model_version":"1"}` |
| Missing `Contract` | **422** `{"type":"missing","loc":["body","Contract"],"msg":"Field required"}` |
| Missing artifact | Startup fails: `RuntimeError: Serving file not found: …/pipeline.joblib`, `Application startup failed. Exiting.` |

## Consistency (tolerance: absolute difference ≤ 1e-6)

| Source | Probability | Version | Difference |
|---|---|---|---|
| Direct Pipeline (`reports/tp06_reference.json`) | 0.6526876524799367 | 1 | — |
| Local API, MLflow stopped (`127.0.0.1:8000`) | 0.6526876524799367 | 1 | 0 |
| Image build steps reproduced without Docker (`127.0.0.1:8001`) | 0.6526876524799367 | 1 | 0 |
| Container `telco-churn-api:v1` (`127.0.0.1:8001`) | not run yet | not run yet | not run yet |

Check command for every row: `uv run --locked python -m telco_churn.check_api --url <URL>`.

## Image

| Item | Value |
|---|---|
| Files | `Dockerfile`, `.dockerignore` (allowlist) |
| Base image | `python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db` |
| uv | `ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d` |
| Install | `uv sync --locked --no-dev --no-editable`; runs as non-root `appuser` |
| Build | `docker build -t telco-churn-api:v1 .` |
| Run | `docker run --rm --name telco-tp06 -p 127.0.0.1:8001:8000 telco-churn-api:v1` |
| Image tag / ID | `telco-churn-api:v1` / `sha256:8b5153780db8876b5a36a5970ff5a18dc521769a288982dd77d938f7d7bf64a9` |
| Built with | Docker Desktop, engine 29.10.1, `linux/arm64`; build time 3 min 14 s; size 1.41 GB |

Image contents checked with `docker image inspect` and a one-off `docker run --entrypoint sh`:
runs as `appuser`; `CMD` starts Uvicorn on `0.0.0.0:8000`; `TELCO_SERVING_DIR=/app/artifacts/serving`;
`pipeline.joblib` and `model_info.json` present and world-readable in that folder; Python 3.12.10
and scikit-learn 1.9.1, matching training; no dev tools (`import pytest` fails).

**Pending:** the API checks against the running container (`docker run … telco-churn-api:v1`, then
`check_api --url http://127.0.0.1:8001`) have not been run yet, so the "Container" row above is
empty. The image's install and run steps were reproduced outside Docker (same files, same `uv sync`
commands, same `TELCO_SERVING_DIR`) and passed all checks; that does not replace the container run.
The image is 1.41 GB mainly because `mlflow` is a runtime dependency of the package; moving it to a
separate dependency group would shrink the serving image.

## Handover

README section "Serving the model (TP06)" lists prerequisites and rebuild/run commands. TP05 checks
still pass with the serving dependencies: Ruff clean, 38 unit tests (including 18 API tests on
synthetic data), pip-audit clean; the 8 integration tests also pass. CI does not depend on MLflow
or on the real artifact.
