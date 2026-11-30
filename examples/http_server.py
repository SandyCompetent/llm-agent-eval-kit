"""Serve the example support bot over HTTP (stdlib only) to try the HTTP target.

    python examples/http_server.py            # listens on http://127.0.0.1:8765/chat
    llm-agent-eval run examples/http_agent.yaml

Local demo only: no authentication, binds to 127.0.0.1.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from support_bot import answer  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/chat":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            message = str(payload["message"])
        except (ValueError, KeyError):
            self.send_error(400, "expected JSON body with a 'message' field")
            return
        body = json.dumps({"reply": {"text": answer(message)}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("support bot on http://127.0.0.1:8765/chat (Ctrl+C to stop)")
    server.serve_forever()
