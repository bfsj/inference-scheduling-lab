"""Start the normal HTTP entrypoint and verify a real spill/restore, cancel, and recovery."""

import argparse
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--router", choices=("work", "capacity"), default="capacity")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-B", "-m", "engine.stream_api", "--model", args.model,
               "--devices", "0", "--pages", "4", "--cpu-pages", "8", "--chunk-budget",
               "128", "--router", args.router, "--port", str(port)]
    def metrics():
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
            conn.request("GET", "/metrics")
            res = conn.getresponse()
            if res.status != 200:
                raise RuntimeError(f"metrics HTTP {res.status}")
            return json.loads(res.read())
    def request(prompt, maximum, cancel=False):
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=60)) as conn:
            conn.request("POST", "/generate", json.dumps(dict(prompt=prompt, max_tokens=maximum)),
                         {"Content-Type": "application/json"})
            res = conn.getresponse()
            if res.status != 200:
                raise RuntimeError((res.status, res.read()))
            events = []
            while True:
                line = res.readline().decode().strip()
                if line.startswith("event: "):
                    events.append(line[7:])
                if line.startswith("data: "):
                    if events[-1] == "error":
                        raise RuntimeError(line)
                    if cancel or events[-1] == "done":
                        res.close()
                        break
                if not line and res.isclosed():
                    raise RuntimeError("premature SSE close")
            return events
    with args.out.with_suffix(".server.log").open("x") as log:
        child = subprocess.Popen(command, env=dict(os.environ, PYTHONUNBUFFERED="1"), stdout=log,
                                 stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 140
            while True:
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("service startup failed; see server log")
                try:
                    initial = metrics()
                    break
                except (ConnectionError, OSError):
                    time.sleep(.2)
            words = (" red", " blue", " green", " white", " red")
            flow = [request(word*256+".", 1) for word in words]
            revisit = metrics()
            ack = revisit["recent_admissions"][-1]
            if ack["cpu_hit_pages"] < 1 or ack["worker_cached_tokens"] < 256:
                raise AssertionError(("worker did not restore the repeat prefix", ack))
            closed = request(" red"*256+"?", 128, cancel=True)
            deadline = time.monotonic() + 10
            while True:
                after_cancel = metrics()
                if after_cancel["cancelled"] and after_cancel["active"] == 0:
                    break
                if time.monotonic() > deadline:
                    raise AssertionError(("queued/active request survived disconnect", after_cancel))
                time.sleep(.01)
            recovered = request("ok", 1)
            final = metrics()
            if final["replicas"][0]["free"] != 4 or final["completed"] != 6:
                raise AssertionError(("service did not recover its GPU pages", final))
            args.out.write_text(json.dumps(dict(command=command, initial=initial, flow=flow,
                                      revisit=revisit, disconnect=closed, after_cancel=after_cancel,
                                      recovery=recovered, final=final), indent=2)+"\n", encoding="utf8")
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(30)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    child.wait(10)


if __name__ == "__main__":
    main()
