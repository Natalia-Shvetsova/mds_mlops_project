import json
import random
from pathlib import Path

import pandas as pd

SEED = 42
COLUMNS = ["source", "segment", "price", "cost"]


def prepare():
    Path("work").mkdir(exist_ok=True)
    rng = random.Random(SEED)
    rows = []
    # генерируем 1500 наблюдений
    for i in range(1500):
        source = rng.choice(["site", "call", "partner"])
        segment = rng.choice(["small", "large"])
        cost = rng.randint(10, 500) * 1000
        price = round(cost * rng.uniform(1.05, 1.65))

        # создаем условную зависимость для учебных целей
        limit = 180000 if segment == "small" else 480000
        chance = 0.04
        if price <= limit and price < cost * 1.35:
            chance = 0.8 if source == "partner" else 0.65
        signed = int(rng.random() < chance)
        rows.append([source, segment, price, cost, signed])

    df = pd.DataFrame(rows, columns=COLUMNS + ["signed"])
    df.to_csv("work/orders.csv", index=False)


def make_cases():
    cases = []
    for i in range(16):
        segment = "small" if i % 2 == 0 else "large"
        cost = [60000, 200000, 250000, 450000][i % 4]
        price = round(cost * (1.2 if i < 8 else 1.5))
        source = ["site", "partner", "call"][i % 3]
        inputs = [source, segment, price, cost]
        expected = int(i < 8 and i % 4 < 2)
        cases.append(("normal", inputs, expected))

    cases += [
        ("boundary", ["site", "small", 180000, 150000], 1),
        ("boundary", ["call", "large", 480001, 400000], 0),
        ("invalid", ["site", "small", -1, 20000], 422),
        ("invalid", ["<script>", "large", 50000, 42000], 422),
    ]
    with open("eval.jsonl", "w", encoding="utf-8") as file:
        for i, (kind, values, expected) in enumerate(cases, 1):
            case = dict(id=i, category=kind, features=dict(zip(COLUMNS, values)), expected=expected)
            print(json.dumps(case), file=file)


if __name__ == "__main__":
    make_cases()
    prepare()
