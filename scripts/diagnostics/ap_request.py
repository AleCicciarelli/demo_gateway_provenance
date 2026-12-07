"""Submit fresh APs directly over HTTP; save requests and raw responses for comparison."""

import argparse
import json
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gateway_provenance.explanation.create_ap_template import build_ap_csv_template


ORIGINAL = (
    "SELECT c.name FROM races r JOIN circuits c ON r.circuitId = c.circuitId "
    "WHERE r.year = 2021 AND r.name = 'Saudi Arabian Grand Prix';"
)
QUOTED = ORIGINAL.replace(".circuitId", '."circuitId"')
TRANSFORMED = QUOTED.replace("r.year =", "r.year::numeric =")
QUERIES = {
    "original": ORIGINAL,
    "quoted": QUOTED,
    "transformed": TRANSFORMED,
    "distinct": TRANSFORMED.replace("SELECT ", "SELECT DISTINCT ", 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=QUERIES)
    parser.add_argument("--url", default="http://localhost:5002")
    parser.add_argument("--no-probability", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    directory = Path(tempfile.mkdtemp(prefix=f"ap-demo-{args.case}-"))
    ap = build_ap_csv_template(
        QUERIES[args.case], ["races.csv", "circuits.csv"],
        probability_columns={"races.csv": "__probability"},
    )
    body = json.dumps(ap, indent=2).encode()
    (directory / "ap.json").write_bytes(body)
    endpoint = args.url.rstrip("/") + "/api/v1/aps/explanation"
    post_url = endpoint + "?probability=" + str(not args.no_probability).lower()
    (directory / "request.json").write_text(json.dumps({
        "method": "POST", "url": post_url, "ap_file": "ap.json",
    }, indent=2))
    print("Evidence directory:", directory, flush=True)
    print("SQL:", QUERIES[args.case], flush=True)
    print("POST:", post_url, flush=True)
    print("Fresh AP UUIDs generated; bucket files are not modified.", flush=True)
    if args.prepare_only:
        return 0

    deadline = time.monotonic() + args.timeout

    def fetch(url, filename, payload=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Client deadline exceeded; the service task is not cancelled.")
        request = Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=min(60, remaining)) as response:
                raw = response.read()
        except HTTPError as exc:
            raw = exc.read()
            (directory / filename).write_bytes(raw)
            print(raw.decode(errors="replace"), flush=True)
            raise
        (directory / filename).write_bytes(raw)
        return json.loads(raw)

    result = fetch(post_url, "submit.json", body)
    task_id = result.get("task_id") or result.get("id")
    if task_id:
        print("Task ID:", task_id, flush=True)
        last_status = None
        while True:
            result = fetch(endpoint + "/" + str(task_id), "result.json")
            status = str(result.get("status", "")).lower()
            if status != last_status:
                print("Status:", status, flush=True)
                last_status = status
            if status in {"success", "completed", "done", "failure", "failed", "error", "revoked"}:
                break
            time.sleep(min(2, max(0, deadline - time.monotonic())))
    print(json.dumps(result, indent=2), flush=True)
    print("Saved evidence:", directory, flush=True)
    return 1 if str(result.get("status", "")).lower() in {"failure", "failed", "error", "revoked"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
