import httpx

url = "http://127.0.0.1:8000"
order = {"source": "site", "segment": "small", "price": 120000, "cost": 100000}

assert httpx.get(url + "/health").json()["status"] == "ok"
version = httpx.get(url + "/version").json()["version"]
result = httpx.post(url + "/predict", json=order)
result.raise_for_status()
assert result.json()["version"] == version
print(result.json())
