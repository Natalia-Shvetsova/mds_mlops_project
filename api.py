import json
import os
import time
import uuid
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, conint

from pipeline import sha

app = FastAPI(title="Прогноз подписания спецификации")
release = json.loads(Path(os.getenv("RELEASE", "work/release.json")).read_text())
if sha(release["path"]) != release["model_hash"]:
    raise ValueError("Model changed")
model = joblib.load(release["path"])
version = release["name"] + "-" + release["model_hash"][:12]


class Order(BaseModel):
    source: Literal["site", "call", "partner"]
    segment: Literal["small", "large"]
    price: conint(strict=True, gt=0, le=1000000)
    cost: conint(strict=True, gt=0, le=1000000)


@app.middleware("http")
async def log_request(request: Request, call_next):
    start = time.perf_counter()
    request.state.id = uuid.uuid4().hex
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request.state.id
        return response
    finally:
        row = dict(request_id=request.state.id, version=version, status=status,
                   prediction=getattr(request.state, "prediction", None),
                   size=request.headers.get("content-length", "0"),
                   ms=round((time.perf_counter() - start) * 1000, 2))
        with open(os.getenv("LOG_FILE", "work/requests.log"), "a") as file:
            print(json.dumps(row), file=file)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def get_version():
    return {"version": version, "run_id": release["run_id"]}


@app.post("/predict")
def predict(order: Order, request: Request):
    df = pd.DataFrame([order.dict()])
    prob = float(model.predict_proba(df)[0, 1])
    request.state.prediction = int(prob > 0.5)
    return dict(prediction=request.state.prediction, probability=round(prob, 4),
                version=version, request_id=request.state.id)
