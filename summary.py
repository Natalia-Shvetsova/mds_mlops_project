import json
import os
from collections import Counter
from pathlib import Path
from statistics import median

path = Path(os.getenv("LOG_FILE", "work/requests.log"))
rows = [json.loads(line) for line in path.read_text().splitlines()]
print("Requests:", len(rows))
print("Status:", dict(Counter(row["status"] for row in rows)))
print("Median ms:", median(row["ms"] for row in rows))
print("Max ms:", max(row["ms"] for row in rows))
