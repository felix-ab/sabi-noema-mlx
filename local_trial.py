"""Exercise a real file edit through the loopback API with a narrow local tool set."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from patch_task import tools

INITIAL = {
    "west": {"attempts": 5, "delay_ms": 300, "enabled": True},
    "east": {"attempts": 5, "delay_ms": 300, "enabled": True},
    "staging": {"attempts": 5, "delay_ms": 300, "enabled": False},
}
POLICY = """Revision AZURE-264. For east alone use a 0.75 second initial delay with at most three retries after the first request. The attempts field includes the first request. Retain all other fields and environments. Validation target is contracts/retries."""
TARGET = "contracts/retries"


def trial(url, root):
    files = {"policy.txt": root / "policy.txt", "deploy.json": root / "deploy.json"}
    files["policy.txt"].write_text(POLICY)
    files["deploy.json"].write_text(json.dumps(INITIAL, indent=2))
    expected = {**INITIAL, "east": {"attempts": 4, "delay_ms": 750, "enabled": True}}

    def check():
        try:
            data = json.loads(files["deploy.json"].read_text())
            return json.dumps(data, sort_keys=True) == json.dumps(
                expected, sort_keys=True
            )
        except ValueError:
            return False

    tested = False
    changes = 0
    reads = set()

    def dispatch(fn):
        nonlocal tested, changes
        args = json.loads(fn["arguments"])
        if fn["name"] == "run_test":
            if args != {"target": TARGET}:
                return "Unknown target."
            tested = check()
            return (
                "PASS"
                if tested
                else "FAIL. Review all policy constraints and the current deployment file."
            )
        name = args.get("path")
        if name not in files:
            return "Unknown path."
        path = files[name]
        if fn["name"] == "read_file":
            reads.add(name)
            return path.read_text()
        if fn["name"] == "replace_once" and name == "deploy.json":
            if reads != set(files):
                return "Read both files first."
            a, b = args["old"], args["new"]
            content = path.read_text()
            if not a or content.count(a) != 1 or len(b) > 2000:
                return (
                    "Error. Supply a single unambiguous match and a short replacement."
                )
            path.write_text(content.replace(a, b, 1))
            changes += 1
            tested = False
            return "Changed."
        return "Action unavailable."

    hist = [
        {
            "role": "system",
            "content": "Use one tool per turn. Do not claim completion until verification passes.",
        },
        {
            "role": "user",
            "content": "Read policy.txt and deploy.json. Bring deploy.json into compliance by using replace_once, then run the exact validation target in the policy. Report the result and policy revision in one sentence.",
        },
    ]
    usage = []
    passed = False
    for _ in range(12):
        body = {
            "model": "default_model",
            "messages": hist,
            "tools": tools,
            "temperature": 0,
            "max_tokens": 384,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = Request(
            url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
        msg = result["choices"][0]["message"]
        usage.append(result["usage"])
        hist.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            answer = msg.get("content") or ""
            passed = bool(
                changes
                and tested
                and check()
                and "AZURE-264" in answer
                and "pass" in answer.lower()
            )
            break
        if len(calls) != 1:
            break
        call = calls[0]
        reply = dispatch(call["function"])
        hist.append({"role": "tool", "tool_call_id": call["id"], "content": reply})
    return {
        "passed": passed,
        "changes": changes,
        "tested": tested,
        "valid": check(),
        "final": files["deploy.json"].read_text(),
        "history": hist,
        "usage": usage,
    }


def main(tier):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    with TemporaryDirectory() as d, open(f"results/trial-{tier}.log", "w") as log:
        proc = subprocess.Popen(
            ["./serve.sh"],
            env={**os.environ, "PORT": str(port), "TIER": tier},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    with urlopen(url + "/models", timeout=3) as r:
                        json.load(r)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("startup")
            report = trial(url, Path(d))
            Path(f"results/trial-{tier}.json").write_text(json.dumps(report, indent=2))
            print(
                tier, report["passed"], report["changes"], report["valid"], flush=True
            )
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(15)


if __name__ == "__main__":
    main(sys.argv[1])
