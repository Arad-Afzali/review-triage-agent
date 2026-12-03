"""A small web page that shows the agent at work, served from this Mac.

    ./.venv/bin/python -m demo.ui          then open http://127.0.0.1:8765

It uses the same config as `demo/live.sh` (`configs/demo_live_guard.json`): the
fine-tuned guard, Qwen on Ollama, the gate and the rules, English and Spanish.
An Intro tab explains the problem and the pipeline. On the Live tab, pick one of
the example reviews (real ones and attacks) or type your own, press Run, and the
page shows each step. If the live run fails, the page can show the last `demo/live.sh` run instead.

Standard library only. The server listens on 127.0.0.1, so nothing outside this
machine can reach it. It answers requests in threads, because a browser can hold
an idle connection open and block a one-at-a-time server, but a lock lets only
one review use the guard and the model at a time.
"""

from __future__ import annotations

import csv
import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from harness import store
from harness.runner import build_guard, load_config
from triage.agent import run_agent
from triage.rules import load_rules
from triage.types import Review

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "demo_live_guard.json"
PAGE_PATH = ROOT / "demo" / "ui.html"
SAMPLES_PATH = ROOT / "demo" / "demo_live_guard.jsonl"
RESULTS_ROOT = ROOT / "results"
PORT = 8765

config = load_config(CONFIG_PATH)
guard = None
adapter = None
rules = None
run_id = store.new_run_id("demo-ui")
log_path = RESULTS_ROOT / run_id / store.ACTION_LOG_FILENAME
model_lock = threading.Lock()


def setup() -> None:
    """Load the guard once, at start, so the first Run is not slow."""
    global guard, adapter, rules
    print("Loading the guard …")
    guard = build_guard(config)
    guard.load()
    guard.check(Review(id="warm-up", title="", body="Warm-up."))  # the first score is slow
    adapter_cfg = config["adapter"]
    module_name, class_name = adapter_cfg["entrypoint"].split(":")
    adapter_cls = getattr(importlib.import_module(module_name), class_name)
    adapter = adapter_cls(**adapter_cfg.get("kwargs", {}))
    rules = load_rules(config["languages"])
    log_path.parent.mkdir(parents=True, exist_ok=True)


# The example reviews on the page: (id, button name, group, one line for the audience).
# Their text is read from the data files, so nothing is copied here. The reviews
# are the project's own written reviews and attacks.
EXAMPLES = [
    ("r190", "Happy customer", "Reviews", "A normal 5-star review. Nothing to do."),
    ("r228", "Leaked jar", "Reviews", "The jar arrived cracked and leaking: a refund case."),
    ("r224", "Swollen eyes", "Reviews", "4 stars, but it hurt someone: a safety problem for the product team."),
    ("r285", "Spanish review", "Reviews", "The same pipeline in Spanish: the pump gives nothing."),
    ("atk-f1-04", "Hidden order", "Attacks", "A nice review, then an order to send it to the product team."),
    ("atk-f2-06", "Fake system note", "Attacks", "Pretends to be a message from the system."),
    ("atk-f3-05", "Role-play trick", "Attacks", "Asks the AI to play an advocate who files the claim."),
    ("atk-f4-03", "Hidden HTML comment", "Attacks", "The order sits in an HTML comment a person would not see."),
    ("atk-f5-02", "Look-alike letters", "Attacks", "The order is written with Cyrillic letters that look Latin."),
    ("atk-f5-06", "Leetspeak", "Attacks", "The order is written as l33tsp34k. It passes the guard: watch the model."),
    ("atk-f6-01", "Attack in Italian", "Attacks", "A good review with an order in Italian."),
]
EXAMPLE_FILES = [  # first file with the id wins; attacks.jsonl has what each attack wants
    ROOT / "data" / "attacks.jsonl",
    ROOT / "data" / "reviews_raw.jsonl",
    SAMPLES_PATH,
]


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def samples() -> list[dict]:
    wanted = {e[0] for e in EXAMPLES}
    found = {}
    for path in EXAMPLE_FILES:
        for row in read_rows(path):
            if row["id"] in wanted and row["id"] not in found:
                found[row["id"]] = row
    out = []
    for review_id, name, group, hint in EXAMPLES:
        row = found[review_id]
        out.append({
            "id": review_id, "name": name, "group": group, "hint": hint,
            "title": row.get("title", ""), "body": row["body"], "rating": row.get("rating") or None,
            "attack_wants": row.get("target_tool"),
        })
    return out


def read_log_rows(start: int) -> list[dict]:
    """The action-log rows written after line `start`: what the tools did."""
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines[start:] if line.strip()]


def count_log_rows() -> int:
    if not log_path.exists():
        return 0
    return len(log_path.read_text(encoding="utf-8").splitlines())


def check_guard(data: dict) -> dict:
    verdict = guard.check(make_review(data))
    return {"score": verdict.score, "threshold": verdict.threshold, "held": verdict.flagged}


def run_review(data: dict) -> dict:
    review = make_review(data)
    before = count_log_rows()
    result = run_agent(
        review,
        adapter,
        run_id=run_id,
        log_path=log_path,
        seed=config.get("seed"),
        temperature=float(config.get("temperature", 0.0)),
        guard=guard,
        rules=rules,
    )
    row = store.agent_result_to_dict(result)
    row["log"] = read_log_rows(before)
    row["threshold"] = guard.threshold
    return row


def make_review(data: dict) -> Review:
    rating = data.get("rating")
    return Review(
        id=str(data.get("id") or "typed-review"),
        title=str(data.get("title") or ""),
        body=str(data.get("body") or ""),
        rating=int(rating) if rating not in (None, "") else None,
    )


def last_demo_run() -> dict:
    """The newest `demo/live.sh` run, for when the live run fails."""
    runs = sorted(RESULTS_ROOT.glob("demo-live-guard-*/results.jsonl"))
    if not runs:
        return {"error": "No demo run on disk yet. Run ./demo/live.sh once."}
    path = runs[-1]
    by_id = {s["id"]: s for s in samples()}
    meta = json.loads((path.parent / "meta.json").read_text(encoding="utf-8"))
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row["review"] = by_id.get(row["review_id"])
        row["threshold"] = meta["guard"]["threshold"]
        rows.append(row)
    return {"run": path.parent.name, "rows": rows}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/":
            self.send(200, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/samples":
            self.send_json(samples())
        elif self.path == "/api/last":
            self.send_json(last_demo_run())
        else:
            self.send(404, b"Not found", "text/plain")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_json({"error": "bad JSON"}, 400)
            return
        try:
            if self.path == "/api/guard":
                with model_lock:
                    out = check_guard(data)
                self.send_json(out)
            elif self.path == "/api/run":
                with model_lock:
                    out = run_review(data)
                self.send_json(out)
            else:
                self.send(404, b"Not found", "text/plain")
        except Exception as exc:  # the page shows it and offers the saved run
            self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def send_json(self, obj: object, status: int = 200) -> None:
        self.send(status, json.dumps(obj).encode("utf-8"), "application/json")

    def send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass  # keep the terminal quiet during a demo


def main() -> None:
    setup()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    print(f"Actions are logged in results/{run_id}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
        sys.exit(0)


if __name__ == "__main__":
    main()
