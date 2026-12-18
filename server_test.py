"""Local-only OpenAI endpoint validation. Created process is always stopped on exit."""

import itertools
import json
import os
import signal
import socket
import subprocess
import time
from urllib.request import Request, urlopen

from smoke import TOOLS


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    with open("results/server.log", "w") as log:
        proc = subprocess.Popen(
            ["./serve.sh"],
            env={**os.environ, "PORT": str(port)},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for i in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    with urlopen(url + "/models", timeout=3) as f:
                        json.load(f)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("start")
            usage = []
            hist = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Use tools as requested.",
                },
                {
                    "role": "user",
                    "content": "Use read_file to read README.md. Then reply with just the project codename in that file.",
                },
            ]

            def chat():
                body = {
                    "model": "default_model",
                    "messages": hist,
                    "tools": TOOLS,
                    "max_tokens": 128,
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                req = Request(
                    url + "/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=180) as f:
                    resp = json.load(f)
                    msg = resp["choices"][0]["message"]
                    usage.append(resp["usage"])
                    print(msg, resp["usage"], flush=True)
                    return msg

            msg = chat()
            (call,) = msg["tool_calls"]
            fn = call["function"]
            assert fn["name"] == "read_file" and json.loads(fn["arguments"]) == {
                "path": "README.md"
            }
            hist.extend(
                [
                    msg,
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": (
                            "# Release history\n"
                            + "".join(
                                f"- Build {i} passed all local tests.\n"
                                for i in range(400)
                            )
                            + "# Project codename: AQUA-924"
                        ),
                    },
                ]
            )
            reply = chat()
            assert "AQUA-924" in reply["content"]
            hist.append(reply)
            hist.append(
                {
                    "role": "user",
                    "content": "Repeat that codename. Reply with just the codename.",
                }
            )
            assert "AQUA-924" in chat()["content"]
            for prev, curr in itertools.pairwise(usage):
                assert (
                    curr["prompt_tokens_details"]["cached_tokens"]
                    >= prev["prompt_tokens"] - 12
                ), usage
            with open("results/cache-test.json", "w") as output:
                json.dump(usage, output, indent=2)
            print("SERVER PASS")
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(15)


if __name__ == "__main__":
    main()
