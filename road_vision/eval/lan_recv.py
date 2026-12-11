"""Scoped one-shot LAN receiver for laptop -> DGX Spark file transfer (the R35 rec_r34 method, ~/rv35/recv.py,
made reusable). HTTP PUT only, only from one client IP, only file names starting with --prefix, writes into --dest
(never overwrites an existing file), prints the sha256 of every part, exits after --minutes or after --expect parts.
No ssh keys or accounts are touched.

  python3 eval/lan_recv.py --bind 192.168.0.209 --allow 192.168.0.95 --prefix rec_r34_seg.tar.part --dest ~/rv35/incoming
  (laptop)  curl.exe -sS -T rec_r34_seg.tar.part00 http://192.168.0.209:8765/rec_r34_seg.tar.part00
The reply body is the receiver's sha256 of the part; compare with Get-FileHash on the laptop."""
import argparse, hashlib, http.server, os, sys, time


def make_handler(allow, prefix, dest, done):
    class H(http.server.BaseHTTPRequestHandler):
        def do_PUT(self):
            if self.client_address[0] != allow:
                self.send_error(403); return
            name = os.path.basename(self.path)
            if not name.startswith(prefix) or name != self.path.lstrip("/"):
                self.send_error(400); return
            out = os.path.join(dest, name)
            if os.path.exists(out):
                self.send_error(409, "exists"); return
            n = int(self.headers.get("Content-Length", "0")); left = n; h = hashlib.sha256()
            with open(out + ".partial", "wb") as f:
                while left > 0:
                    b = self.rfile.read(min(1 << 20, left))
                    if not b:
                        break
                    f.write(b); h.update(b); left -= len(b)
            if left == 0:
                os.replace(out + ".partial", out); done.append((name, n, h.hexdigest()))
                sys.stderr.write(f"OK {name} {n} {h.hexdigest()}\n"); sys.stderr.flush()
            self.send_response(201 if left == 0 else 400); self.end_headers()
            self.wfile.write((h.hexdigest() + "\n").encode())

        def log_message(self, *a):
            sys.stderr.write("%s %s\n" % (self.client_address[0], a))
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", required=True); ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--allow", required=True); ap.add_argument("--prefix", required=True)
    ap.add_argument("--dest", default=os.path.expanduser("~/rv35/incoming"))
    ap.add_argument("--minutes", type=float, default=25.0); ap.add_argument("--expect", type=int, default=0)
    a = ap.parse_args()
    if not a.prefix or "/" in a.prefix:
        raise SystemExit("--prefix must be a plain file-name prefix")
    os.makedirs(a.dest, exist_ok=True)
    done, end = [], time.time() + 60.0 * a.minutes
    s = http.server.ThreadingHTTPServer((a.bind, a.port), make_handler(a.allow, a.prefix, a.dest, done)); s.timeout = 5
    print(f"lan_recv on {a.bind}:{a.port} allow {a.allow} prefix {a.prefix} -> {a.dest}, {a.minutes} min", flush=True)
    while time.time() < end and not (a.expect and len(done) >= a.expect):
        s.handle_request()
    s.server_close()
    print(f"lan_recv done: {len(done)} parts", flush=True)
    for name, n, h in done:
        print(f"  {name} {n} {h}", flush=True)


if __name__ == "__main__":
    main()
