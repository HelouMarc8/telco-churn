import argparse
import json
from pathlib import Path
import platform

import joblib
import mlflow
from mlflow import MlflowClient
import mlflow.sklearn
import pandas as pd
import sklearn

from telco_churn.dataset import file_sha256
from telco_churn.prediction import predict
from telco_churn.tracking import REGISTERED_MODEL, TRACKING_URI

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HANDOVER = PROJECT_ROOT / "reports" / "tp03_handover.json"
SERVING_DIR = PROJECT_ROOT / "artifacts" / "serving"
EXAMPLE = PROJECT_ROOT / "examples" / "customer.json"
REFERENCE = PROJECT_ROOT / "reports" / "tp06_reference.json"


def main():
    handover = json.loads(HANDOVER.read_text())
    parser = argparse.ArgumentParser(description="Freeze a numbered registered model for serving.")
    parser.add_argument("--version", type=int, default=handover["registered_version"])
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    model_version = client.get_model_version(REGISTERED_MODEL, str(args.version))
    run = client.get_run(model_version.run_id)
    threshold = float(run.data.params["threshold"])
    model_uri = f"models:/{REGISTERED_MODEL}/{model_version.version}"

    pipeline = mlflow.sklearn.load_model(model_uri)
    SERVING_DIR.mkdir(parents=True, exist_ok=True)
    artifact = SERVING_DIR / "pipeline.joblib"
    joblib.dump(pipeline, artifact)

    classes = [int(c) for c in pipeline.classes_]
    info = {
        "registered_model": REGISTERED_MODEL,
        "model_version": str(model_version.version),
        "model_uri": model_uri,
        "source_run_id": model_version.run_id,
        "run_name": run.info.run_name,
        "git_commit": run.data.tags.get("git_commit"),
        "data_sha256": run.data.tags.get("data_sha256"),
        "threshold": threshold,
        "features": list(pipeline.feature_names_in_),
        "classes": classes,
        "positive_class_index": classes.index(1),
        "pipeline_sha256": file_sha256(artifact),
        "exported_with": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }
    (SERVING_DIR / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")

    reloaded = joblib.load(artifact)
    customer = pd.DataFrame([json.loads(EXAMPLE.read_text())])
    reference = predict(reloaded, customer, threshold)
    record = {
        "request": str(EXAMPLE.relative_to(PROJECT_ROOT)),
        "model_uri": model_uri,
        "model_version": info["model_version"],
        "pipeline_sha256": info["pipeline_sha256"],
        "classes": classes,
        "positive_class_index": info["positive_class_index"],
        "churn_probability": float(reference["churn_probability"].iloc[0]),
        "churn_prediction": int(reference["churn_prediction"].iloc[0]),
        "tolerance": 1e-6,
    }
    REFERENCE.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
