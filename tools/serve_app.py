"""Local test server (http://127.0.0.1:8770) for app/. For the built site: python tools/serve_app.py dist 8771
Sends the headers listed in the served folder's _headers file (same file the real host uses: COOP/COEP for
multi-threaded WASM, the content security policy, caching), so local tests match the deployed site.
Local only: binds to 127.0.0.1. Caching is switched off locally (no-store) so edits show on reload."""
import http.server, os, sys, functools

MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ROOT = os.path.abspath(os.path.join(MAIN, sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SERVE_DIR", "app")))


def read_headers(path):
    """Cloudflare Pages / Netlify _headers format: a path pattern line, then indented 'Name: value' lines."""
    rules, cur = [], None
    if not os.path.exists(path):
        return rules
    for line in open(path, encoding="utf8"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            cur = (line.strip(), []); rules.append(cur)
        elif cur and ":" in line:
            k, v = line.strip().split(":", 1); cur[1].append((k.strip(), v.strip()))
    return rules


RULES = read_headers(os.path.join(ROOT, "_headers"))


class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript",
                      ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json",
                      ".onnx": "application/octet-stream", ".bin": "application/octet-stream"}

    def end_headers(self):
        p = self.path.split("?")[0]
        for pat, hdrs in RULES:
            if p == pat or (pat.endswith("*") and p.startswith(pat[:-1])):
                for k, v in hdrs:
                    if k.lower() != "cache-control":
                        self.send_header(k, v)
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[2] if len(sys.argv) > 2 else os.environ.get("PORT", 8770))
    print(f"serving {ROOT} at http://127.0.0.1:{port} with {sum(len(h) for _, h in RULES)} headers from _headers", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=ROOT)).serve_forever()
