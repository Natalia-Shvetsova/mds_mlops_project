import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import httpx
from api import app, model
from pipeline import validate


async def check():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/health")).json()["status"] == "ok"
        version = (await client.get("/version")).json()["version"]
        for line in Path("eval.jsonl").read_text().splitlines():
            case = json.loads(line)
            if case["category"] == "invalid":
                with patch.object(model, "predict_proba") as mock:
                    res = await client.post("/predict", json=case["features"])
                    assert res.status_code == 422
                    mock.assert_not_called()
            else:
                res = await client.post("/predict", json=case["features"])
                assert res.status_code == 200
                assert res.json()["version"] == version
                assert res.json()["prediction"] in [0, 1]
                assert res.json()["request_id"] == res.headers["X-Request-ID"]
        with patch.object(model, "predict_proba") as mock:
            assert (await client.post("/predict", json={})).status_code == 422
            mock.assert_not_called()


if __name__ == "__main__":
    asyncio.run(check())
    try:
        validate("dummy")
    except SystemExit as error:
        assert "BLOCKED" in str(error)
    else:
        raise AssertionError("Dummy passed")
    print("API and gate OK")
