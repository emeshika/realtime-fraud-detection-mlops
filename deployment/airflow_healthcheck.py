import json
from urllib.request import urlopen

with urlopen("http://127.0.0.1:8080/api/v2/monitor/health", timeout=5) as response:
    health = json.load(response)

raise SystemExit(0 if all(
    health[name]["status"] == "healthy"
    for name in ("metadatabase", "scheduler", "dag_processor")
) else 1)
