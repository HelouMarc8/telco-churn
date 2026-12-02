import argparse
import json
import math
from pathlib import Path
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "examples" / "customer.json"
REFERENCE = PROJECT_ROOT / "reports" / "tp06_reference.json"


def call(method, url, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def main():
    parser = argparse.ArgumentParser(description="Check the churn API against the reference.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    customer = json.loads(EXAMPLE.read_text())
    reference = json.loads(REFERENCE.read_text())
    results = []

    status, health = call("GET", f"{args.url}/health")
    print(f"GET /health -> {status} {health}")
    results.append(
        ("health 200", status == 200 and health.get("status") == "ok"),
    )
    results.append(("health version", health.get("model_version") == reference["model_version"]))

    status, body = call("POST", f"{args.url}/predict", customer)
    print(f"POST /predict -> {status} {body}")
    probability = body.get("churn_probability", float("nan"))
    diff = abs(probability - reference["churn_probability"])
    print(
        f"reference={reference['churn_probability']!r} api={probability!r} "
        f"|diff|={diff:.3e} tolerance={reference['tolerance']}"
    )
    results.append(("predict 200", status == 200))
    results.append(("probability in [0, 1]", math.isfinite(probability) and 0 <= probability <= 1))
    results.append(("predict version", body.get("model_version") == reference["model_version"]))
    results.append(("matches reference", diff <= reference["tolerance"]))

    broken = {k: v for k, v in customer.items() if k != "Contract"}
    status, error = call("POST", f"{args.url}/predict", broken)
    print(f"POST /predict without Contract -> {status} {error}")
    missing = [d for d in error.get("detail", []) if d.get("loc") == ["body", "Contract"]]
    results.append(("missing field 422", status == 422 and bool(missing)))

    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(ok for _, ok in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
