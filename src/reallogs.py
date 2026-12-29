"""Real tool logs: every log is the captured output of a real tool run (pytest, ninja with zig cc, a numpy training loop, a Python HTTP server
handling real requests). A fault is injected at a chosen position; the question facts are known by construction and checked against the output.

python -m src.reallogs   # writes results/reallogs.json
"""
import json, logging, os, random, re, subprocess, sys, tempfile, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
KINDS = ["pytest", "build", "train", "server"]
POS = [0.1, 0.35, 0.65, 0.9]
QUESTIONS = {
    "pytest": "Which test case failed? Give its parameters from the test id and the two values compared in the failing assertion.",
    "build": "What is the compile error: which undeclared function, in which file and at which line? Answer briefly.",
    "train": "At which epoch did the loss first become nan and what was the learning rate printed on that line?",
    "server": "Which request failed with HTTP 500: give the request id, the path and the duration in ms.",
}


def _run(cmd, cwd, env=None, timeout=600):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    return (p.stdout + p.stderr)


def gen_pytest(seed, pos):
    r = random.Random(f"pytest-{seed}-{pos}")
    n = r.randint(260, 420); k = max(0, min(n - 1, int(pos * n))); a = r.randint(100, 999)
    mul, add = r.randint(3, 9), r.randint(1, 50)
    cases = [(i, (i * i * mul + add) % 997) for i in range(n)]
    i_bad, exp = cases[k]; actual = (exp + r.randint(1, 900)) % 997 or 1
    cases[k] = (i_bad, actual if actual != exp else exp + 1); wrong = cases[k][1]
    src = ("import warnings\nimport pytest\n\n"
           f"def model(i):\n    return (i * i * {mul} + {add}) % 997\n\n"
           f"CASES = {cases!r}\n\n"
           "@pytest.mark.parametrize('i,expected', CASES)\ndef test_value(i, expected):\n"
           "    if i % 37 == 5:\n        warnings.warn('deprecated fixture usage', DeprecationWarning)\n    assert model(i) == expected\n")
    with tempfile.TemporaryDirectory() as d:
        Path(d, "test_suite.py").write_text(src)
        out = _run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", "test_suite.py"], d)
    out = re.sub(r"/tmp/\S+/", "", out); out = re.sub(r"rootdir: .*", "rootdir: /work", out)
    out = re.sub(r"in \d+\.\d+s", "in 1.00s", out)
    facts = [str(i_bad), str(wrong), str(exp)]
    key = next(l for l in out.split("\n") if f"test_value[{i_bad}-{wrong}]" in l and "FAILED" in l)
    return out, QUESTIONS["pytest"], facts, key


def gen_build(seed, pos):
    r = random.Random(f"build-{seed}-{pos}")
    n = r.randint(150, 260); k = max(0, min(n - 1, int(pos * n))); line = r.randint(3, 9); sym = f"missing_fn_{r.randint(10, 99)}"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "src").mkdir()
        cc = Path(d) / "cc.sh"; cc.write_text(f'#!/bin/sh\nexec {sys.executable} -m ziglang cc "$@"\n'); cc.chmod(0o755)
        rules = f"rule cc\n  command = {cc} -Wall -c $in -o $out\n  description = CC $in\n"
        edges = []
        for i in range(n):
            body = [f"int f_{i}(int x) {{"] + ["    int unused_%d = x;" % j if r.random() < 0.06 else f"    x += {j};" for j in range(line - 2)]
            body.append(f"    return {sym}(x);" if i == k else f"    return x + {i};"); body.append("}")
            if i == k:
                body = body[:line - 1] + [body[-2], body[-1]] if False else body
            Path(d, "src", f"f_{i}.c").write_text("\n".join(body) + "\n")
            edges.append(f"build obj_{i}.o: cc src/f_{i}.c")
        Path(d, "build.ninja").write_text(rules + "\n".join(edges) + "\n")
        out = _run([sys.executable, "-m", "ninja", "-j", "16", "-k", "0"], d, timeout=1800)
    out = re.sub(r"/tmp/\S+?/src", "src", out); out = re.sub(r"/tmp/\S+/", "", out)
    errl = next((l for l in out.split("\n") if "error" in l and sym in l), None)
    m = re.search(r"(src/f_\d+\.c):(\d+):\d+: error", errl or "")
    facts = [sym, m.group(1), m.group(2)] if m else [sym, f"f_{k}.c"]
    return out, QUESTIONS["build"], facts, errl


def gen_train(seed, pos):
    r = random.Random(f"train-{seed}-{pos}")
    n = r.randint(260, 420); jump = max(1, min(n - 60, int(pos * n))); lr0 = r.choice([0.01, 0.02, 0.05])
    script = f'''
import numpy as np, warnings
rng = np.random.default_rng({seed * 1000 + int(pos * 100)})
X = rng.normal(size=(256, 8)); y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(256, 1))
W1 = rng.normal(size=(8, 32)) * 0.3; W2 = rng.normal(size=(32, 1)) * 0.3
lr = {lr0}
for epoch in range({n}):
    if epoch == {jump}: lr = lr * 1e6
    h = np.tanh(X @ W1); p = h @ W2; e = p - y; loss = float((e ** 2).mean())
    g2 = h.T @ e * 2 / len(X); g1 = X.T @ ((e @ W2.T) * (1 - h ** 2)) * 2 / len(X)
    W2 = W2 - lr * g2; W1 = W1 - lr * g1
    print(f"epoch {{epoch}} loss {{loss:.4f}} lr {{lr:.1e}} acc {{100 * float((abs(e) < 0.2).mean()):.2f}}", flush=True)
'''
    with tempfile.TemporaryDirectory() as d:
        Path(d, "train.py").write_text(script)
        out = _run([sys.executable, "-W", "default", "train.py"], d)
    out = re.sub(r"/tmp/\S+/", "", out)
    lines = out.split("\n"); idx = next(i for i, l in enumerate(lines) if re.match(r"epoch \d+ loss nan ", l))
    m = re.match(r"epoch (\d+) loss nan lr (\S+)", lines[idx])
    return out, QUESTIONS["train"], [m.group(1), m.group(2)], lines[idx]


HEX = "0123456789abcdef"


def gen_server(seed, pos):
    r = random.Random(f"server-{seed}-{pos}")
    n = r.randint(260, 420); k = max(0, min(n - 1, int(pos * n))); rid_bad = "".join(r.choice(HEX) for _ in range(8))
    paths = [f"/api/v1/item{r.randint(1, 50)}" for _ in range(n)]; delay = r.uniform(0.9, 2.5)
    buf = []
    logger = logging.getLogger(f"srv{seed}{pos}"); logger.setLevel(logging.DEBUG); logger.handlers = []
    class H(logging.Handler):
        def emit(self, rec): buf.append(self.format(rec))
    h = H(); h.setFormatter(logging.Formatter("%(levelname)s %(message)s")); logger.addHandler(h)
    state = {"i": 0}; rr = random.Random(f"ids-{seed}-{pos}")
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            t0 = time.monotonic(); i = state["i"]; state["i"] += 1
            rid = rid_bad if i == k else "".join(rr.choice(HEX) for _ in range(8))
            try:
                if i == k:
                    time.sleep(delay); 1 / 0
                if i % 17 == 3:
                    time.sleep(0.02)
                if i % 23 == 7:
                    logger.warning(f"request_id={rid} slow upstream retry=1"); 
                status = 404 if i % 29 == 11 else 200
                self.send_response(status); self.end_headers(); self.wfile.write(b"ok")
            except Exception:
                status = 500; self.send_response(500); self.end_headers(); self.wfile.write(b"err")
                logger.exception(f"request_id={rid} path={self.path} unhandled exception")
            ms = int((time.monotonic() - t0) * 1000)
            logger.log(logging.ERROR if status == 500 else logging.INFO, f"request_id={rid} path={self.path} status={status} took={ms}ms")
            if i == k:
                state["ms"] = ms
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler); th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    port = srv.server_address[1]
    for p in paths:
        try:
            urlopen(f"http://127.0.0.1:{port}{p}", timeout=30).read()
        except HTTPError:
            pass
    srv.shutdown(); srv.server_close()
    text = "\n".join(buf) + "\n"; text = re.sub(r"File \"[^\"]*/", 'File "', text)
    key = next(l for l in text.split("\n") if f"request_id={rid_bad}" in l and "status=500" in l)
    path_bad = paths[k]
    return text, QUESTIONS["server"], [rid_bad, path_bad, str(state["ms"])], key


GEN = {"pytest": gen_pytest, "build": gen_build, "train": gen_train, "server": gen_server}


def main(smoke=False):
    out = ROOT / "results" / ("reallogs_smoke.json" if smoke else "reallogs.json"); out.parent.mkdir(exist_ok=True)
    rows = []
    seeds = [0] if smoke else list(range(10))
    for seed in seeds:
        for kind in KINDS:
            for pos in (POS[:2] if smoke else POS):
                t0 = time.time(); text, q, facts, key = GEN[kind](seed, pos)
                lines = text.split("\n"); kidx = next((i for i, l in enumerate(lines) if key and key in l), -1)
                rows.append({"kind": kind, "seed": seed, "pos": pos, "text": text, "question": q, "facts": facts, "key": key, "key_pos": round(kidx / max(1, len(lines)), 3), "n_lines": len(lines)})
                print(kind, seed, pos, len(lines), "lines key at", rows[-1]["key_pos"], facts, round(time.time() - t0, 1), "s", flush=True)
    out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv)
