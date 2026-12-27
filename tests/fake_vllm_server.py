# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""A stand-in for ``vllm serve`` with vLLM 0.35's response shapes and speculation counters.

Run as a script it takes the flags the benchmark passes, plus ``--fault`` to misbehave.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeVllm(ThreadingHTTPServer):
    """Each request takes ``steps`` verification steps, step i accepting ``(i + shift) % (k + 1)``."""

    daemon_threads = True

    def __init__(self, port=0, model="target", k=3, steps=8, shift=0, fault=None):
        super().__init__(("127.0.0.1", port), _Handler)
        self.model, self.k, self.steps, self.shift, self.fault = model, k, steps, shift, fault
        self.totals = [0, 0, 0]
        self.lock = threading.Lock()
        self.bodies = []

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def complete(self, body):
        prompt = body["messages"][0]["content"]
        with self.lock:
            self.bodies.append(body)
            first = len(self.bodies) == 1
        # Longer prompts take more steps, so that prompts differ in weight.
        accepted = [(i + self.shift) % (self.k + 1) for i in range(self.steps + len(prompt) % 3)]
        if self.k == 0:
            accepted = [0] * 20
        if self.fault == "never_accepts":
            accepted = [0] * len(accepted)
        tokens = list(range(100, 101 + len(accepted) + sum(accepted)))
        histogram = [accepted.count(j) for j in range(self.k + 1)]
        drafted = 0 if self.fault == "no_drafts" else self.k * len(accepted)
        metrics = {
            "speculative_decoding": {
                "acceptance_histogram": histogram,
                "num_draft_tokens": drafted,
                "num_verified_draft_tokens": drafted,
            }
        }
        if self.fault == "inactive":
            metrics["speculative_decoding"].update(
                acceptance_histogram=[0] * (self.k + 1),
                num_draft_tokens=0,
                num_verified_draft_tokens=0,
            )
        elif self.fault == "uncovered":
            tokens += [1] * 50
        elif self.fault == "overcounted":
            tokens = tokens[:3]
        if self.k == 0 or self.fault == "no_metrics" or (self.fault == "one_missing" and first):
            metrics = None
        if self.fault != "inactive" and not (self.fault == "lost_counter" and first):
            with self.lock:
                for i, n in enumerate((len(accepted), drafted, sum(accepted))):
                    self.totals[i] += n
        return {
            "prompt_token_ids": [ord(c) for c in prompt] + [1] * (self.fault == "other_template"),
            "choices": [{"token_ids": tokens, "finish_reason": "stop"}],
            "metrics": metrics,
        }

    def metrics_text(self):
        if self.k == 0:
            return "vllm:num_requests_running 0.0\n"
        names = ("drafts", "draft_tokens", "accepted_tokens")
        return (
            "".join(
                f"# TYPE vllm:spec_decode_num_{name}_total counter\n"
                f'vllm:spec_decode_num_{name}_total{{engine="0",model_name="m"}} {float(total)}\n'
                for name, total in zip(names, self.totals)
            )
            + 'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 99.0\n'
        )


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, value, status=200):
        data = (value if isinstance(value, str) else json.dumps(value)).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(
            {
                "/health": "",
                "/version": {"version": "0.35.0"},
                "/metrics": self.server.metrics_text(),
                "/v1/models": {"data": [{"id": "served", "root": self.server.model}]},
            }[self.path]
        )

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.server.fault == "http_error":
            self._send({"error": "prompt too long"}, 400)
        else:
            self._send(self.server.complete(body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command")
    parser.add_argument("model")
    parser.add_argument("--port", type=int)
    parser.add_argument("--speculative-config", type=json.loads)
    parser.add_argument("--fault")
    args, _ = parser.parse_known_args()
    if args.fault == "crash":
        raise SystemExit("out of memory")
    k = args.speculative_config["num_speculative_tokens"] if args.speculative_config else 0
    FakeVllm(args.port, args.model, k, fault=args.fault).serve_forever()
