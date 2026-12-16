"""Tiny local server for the phone benchmark. Listens on 127.0.0.1 only; the phone reaches it through
`adb reverse tcp:8765 tcp:8765` over USB. Sends COOP/COEP headers so the browser allows multi-threaded WASM,
and writes each POST /result to results.jsonl."""
import http.server, os

ROOT = os.path.dirname(os.path.abspath(__file__))
DIST = os.path.realpath(os.path.join(ROOT, "node_modules", "onnxruntime-web", "dist"))


class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript",
                      ".js": "text/javascript", ".wasm": "application/wasm", ".onnx": "application/octet-stream",
                      ".json": "application/json", ".html": "text/html"}

    def translate_path(self, path):
        p = path.split("?", 1)[0].split("#", 1)[0]
        if p.startswith("/ort/"):
            full = os.path.realpath(os.path.join(DIST, p[5:]))
            return full if full.startswith(DIST) else os.path.join(DIST, "__denied__")
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        if self.path != "/result":
            self.send_response(404); self.end_headers(); return
        body = self.rfile.read(int(self.headers.get("content-length", 0)))
        with open(os.path.join(ROOT, "results.jsonl"), "ab") as f:
            f.write(body + b"\n")
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("serving on http://127.0.0.1:8765", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", 8765), lambda *a, **k: H(*a, directory=ROOT, **k)).serve_forever()
