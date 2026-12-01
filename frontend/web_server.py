import argparse
import functools
import http.server
import json
import os
import socketserver
import sys
import urllib.error
import urllib.request


class ProxyHandler(http.server.SimpleHTTPRequestHandler):
    api_base: str = "http://127.0.0.1:8000"

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write(f"[web] {self.address_string()} - {format % args}\n")

    def _send_json(self, code: int, payload: object) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _forward(self, method: str) -> None:
        upstream_path = "/health" if self.path.startswith("/api/health") else "/predict"
        url = f"{self.api_base.rstrip('/')}{upstream_path}"
        body = None
        headers = {}
        if method == "POST":
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                raw = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        except urllib.error.HTTPError as exc:
            err_raw = exc.read()
            self.send_response(exc.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_raw)))
            self.end_headers()
            self.wfile.write(err_raw)
        except Exception as exc:
            self._send_json(502, {"detail": f"Upstream FastAPI unreachable at {url}: {exc}"})

    def do_GET(self) -> None:
        if self.path.startswith("/api/health"):
            self._forward("GET")
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path.startswith("/api/predict"):
            self._forward("POST")
            return
        self._send_json(404, {"detail": "Not found"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve local browser UI and proxy FastAPI endpoints.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=3000, help="Port to bind (default: 3000)")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="FastAPI base URL (default: http://127.0.0.1:8000)")
    args = parser.parse_args(argv)

    web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
    ProxyHandler.api_base = args.api_url
    handler = functools.partial(ProxyHandler, directory=web_dir)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((args.host, args.port), handler) as httpd:
        url = f"http://{args.host}:{args.port}"
        print(f"Browser frontend running at {url} (proxying to {args.api_url})")
        print("Press Ctrl+C to stop.")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped browser server.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
