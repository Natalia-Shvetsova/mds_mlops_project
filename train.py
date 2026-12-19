from features import add_ratio
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data import COLUMNS, SEED

MIN_F1 = 0.55


def build_model(name):
    models = {
        "baseline": LogisticRegression(class_weight="balanced", random_state=SEED),
        "forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "dummy": DummyClassifier(strategy="constant", constant=0),
    }
    numbers = ["price", "cost"]
    if name == "forest":
        numbers.append("ratio")
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["source", "segment"]),
        ("num", StandardScaler(), numbers),
    ])
    return Pipeline([("ratio", FunctionTransformer(add_ratio)), ("prep", prep), ("model", models[name])])


def evaluate(name):
    df = pd.read_csv("work/orders.csv")
    train, test = train_test_split(df, test_size=0.25, random_state=SEED, stratify=df.signed)
    model = build_model(name)
    model.fit(train[COLUMNS], train.signed)
    pred = model.predict(test[COLUMNS])
    result = {
        "name": name,
        "f1": float(f1_score(test.signed, pred)),
        "matrix": confusion_matrix(test.signed, pred).tolist(),
        "threshold": MIN_F1,
    }
    errors = test.loc[test.signed != pred].copy()
    errors["pred"] = pred[test.signed != pred]
    folder = Path("work") / name
    folder.mkdir(exist_ok=True)
    errors.to_csv(folder / "errors.csv", index=False)
    cases = pd.read_json("eval.jsonl", lines=True)
    valid = cases[cases.category != "invalid"].copy()
    x = pd.DataFrame(valid.features.tolist())
    valid["prediction"] = model.predict(x)
    valid.to_csv(folder / "cases.csv", index=False)
    result["cases_correct"] = int((valid.prediction == valid.expected).sum())
    joblib.dump(model, folder / "model.joblib")
    print(result)
    return result


if __name__ == "__main__":
    for name in ["baseline", "forest", "dummy"]:
        evaluate(name)
