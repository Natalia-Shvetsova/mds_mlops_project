import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import sklearn

from data import prepare, SEED
from train import evaluate, MIN_F1


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def tracking():
    import mlflow
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("orders")
    return mlflow


def log_run(folder, report):
    mlflow = tracking()
    model = joblib.load(folder / "model.joblib")
    with mlflow.start_run(run_name=report["name"]) as run:
        report["run_id"] = run.info.run_id
        mlflow.log_params(model.named_steps["model"].get_params())
        mlflow.log_params({"seed": SEED, "min_f1": MIN_F1, "test_size": 0.25})
        mlflow.log_metric("f1", report["f1"])
        for key in ["commit", "data", "eval", "features", "python", "sklearn", "command"]:
            mlflow.set_tag(key, report[key])
        save(folder / "report.json", report)
        for file in ["errors.csv", "cases.csv", "report.json"]:
            mlflow.log_artifact(str(folder / file))
        mlflow.sklearn.log_model(model, artifact_path="model")


def run_eval(name, local):
    folder = Path("work") / name
    report = evaluate(name)
    commit = "archive-v1"
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        if git.returncode == 0:
            commit = git.stdout.strip()
    except (FileNotFoundError, PermissionError):
        pass
    report.update(commit=commit, python=platform.python_version(),
                  sklearn=sklearn.__version__, command="python " + " ".join(sys.argv),
                  features="ratio-v2" if name == "forest" else "basic-v1",
                  data=sha("work/orders.csv"), eval=sha("eval.jsonl"),
                  model_hash=sha(folder / "model.joblib"), run_id=None)
    if not local:
        log_run(folder, report)
    save(folder / "report.json", report)


def validate(name):
    folder = Path("work") / name
    report = json.loads((folder / "report.json").read_text())
    if report["model_hash"] != sha(folder / "model.joblib"):
        raise ValueError("Model changed")
    if report["data"] != sha("work/orders.csv") or report["eval"] != sha("eval.jsonl"):
        raise ValueError("Data changed")
    if report["f1"] < MIN_F1:
        raise SystemExit("BLOCKED: F1 below threshold")
    print("PASS", name)
    return report


def publish(name, local):
    report = validate(name)
    if not local:
        if not report["run_id"]:
            raise ValueError("Run evaluate with MLflow first")
        mlflow = tracking()
        uri = "runs:/" + report["run_id"] + "/model"
        version = mlflow.register_model(uri, "order-success")
        report["registry"] = version.version
    key = name + "-" + report["model_hash"][:12]
    path = Path("work") / (key + ".joblib")
    path.write_bytes((Path("work") / name / "model.joblib").read_bytes())
    report["path"] = str(path.as_posix())
    current = Path("work/release.json")
    if current.exists():
        old = json.loads(current.read_text())
        if old["name"] != name:
            save("work/previous.json", old)
    save(current, report)


def rollback():
    old = json.loads(Path("work/previous.json").read_text())
    if old["f1"] < MIN_F1 or sha(old["path"]) != old["model_hash"]:
        raise ValueError("Invalid previous release")
    current = json.loads(Path("work/release.json").read_text())
    save("work/release.json", old)
    save("work/previous.json", current)


if __name__ == "__main__":
    step = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "forest"
    local = "--local" in sys.argv
    if step in ["prepare", "all"]:
        prepare()
    if step in ["evaluate", "all"]:
        run_eval(name, local)
    if step in ["validate", "all"]:
        validate(name)
    if step in ["publish", "all"]:
        publish(name, local)
    if step == "rollback":
        rollback()

