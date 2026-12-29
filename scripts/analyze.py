"""Pre-registered analysis: results/raw_{qwen,phi}.json -> results/summary.{json,md}.
Real tool logs (pytest, ninja with zig cc, a numpy training loop, a Python HTTP server handling real requests): 4 kinds x 4 key positions x 10 seeds = 160 logs; five strategies (head, tail, head_tail, errors, grep_q) at 500, 1000 and 2000 tokens, plus the full log; two models (Qwen2.5-7B-Instruct-AWQ, Phi-4-mini-instruct); an answer is correct if it contains every fact of the key line (a fact may be followed by letters such as a unit, not by a digit).
Confirmatory (Holm over 4): at 1000 tokens, for each model, `errors` and `grep_q` each answer more questions correctly than `head_tail` (exact McNemar on paired logs) with a difference of at least +20 pp. H1 = all four confirmed.
Exploratory: other budgets; accuracy by kind; full-log ceiling; key line kept; tokens; the difference between models."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ["qwen", "phi"]; STRATS = ["head", "tail", "head_tail", "errors", "grep_q"]; BUDGETS = [500, 1000, 2000]; KINDS = ["pytest", "build", "train", "server"]


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    L = []; out = {}
    data = {m: json.loads((RES / f"raw_{m}.json").read_text(encoding="utf-8")) for m in MODELS}
    key = lambda r: (r["kind"], r["seed"], r["pos"])
    idx = {m: {(r["strategy"], r["budget"], key(r)): r for r in data[m]} for m in MODELS}
    keys = sorted({key(r) for r in data["qwen"]})
    for m in MODELS:
        L += [f"Model {m}: accuracy (%) by strategy and budget ({len(keys)} logs; overflow counted wrong)", "", "| Strategy | 500 | 1000 | 2000 | Tokens at 1000 | Key line kept at 1000 (%) |", "|---|---|---|---|---|---|"]
        full = [idx[m][("full", None, k)] for k in keys]
        L.append(f"| full | {100 * np.mean([r['correct'] for r in full]):.1f} | | | {np.mean([r['tokens'] for r in full]):.0f} | 100 |")
        for s in STRATS:
            row = [100 * np.mean([idx[m][(s, b, k)]["correct"] for k in keys]) for b in BUDGETS]
            tk = np.mean([idx[m][(s, 1000, k)]["tokens"] for k in keys]); kk = 100 * np.mean([idx[m][(s, 1000, k)]["key_kept"] for k in keys])
            L.append(f"| {s} | " + " | ".join(f"{v:.1f}" for v in row) + f" | {tk:.0f} | {kk:.0f} |")
            out[f"{m}_{s}"] = dict(zip(map(str, BUDGETS), row))
        out[f"{m}_full"] = 100 * np.mean([r["correct"] for r in full]); L.append("")
        L += [f"Model {m}, accuracy (%) at 1000 tokens by log kind", "", "| Strategy | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS)]
        for s in ["full"] + STRATS:
            b = None if s == "full" else 1000
            L.append(f"| {s} | " + " | ".join(f"{100 * np.mean([idx[m][(s, b, k)]['correct'] for k in keys if k[0] == kd]):.0f}" for kd in KINDS) + " |")
        L.append("")
    cons = []
    for m in MODELS:
        for s in ("errors", "grep_q"):
            x = sum(1 for k in keys if idx[m][(s, 1000, k)]["correct"] and not idx[m][("head_tail", 1000, k)]["correct"]); y = sum(1 for k in keys if idx[m][("head_tail", 1000, k)]["correct"] and not idx[m][(s, 1000, k)]["correct"])
            d = np.mean([idx[m][(s, 1000, k)]["correct"] for k in keys]) - np.mean([idx[m][("head_tail", 1000, k)]["correct"] for k in keys])
            cons.append((m, s, d, x, y, stats.binomtest(x, x + y, 0.5).pvalue if x + y else 1.0))
    ph = holm(np.array([c[5] for c in cons]))
    L += ["Confirmatory (Holm over 4): strategy against head_tail at 1000 tokens, exact McNemar, threshold +20 pp", "", "| Model | Strategy | Difference (pp) | only strategy right | only head_tail right | p (Holm) | Confirmed? |", "|---|---|---|---|---|---|---|"]
    conf = []
    for (m, s, d, x, y, p), pp in zip(cons, ph):
        ok = bool(pp < 0.05 and d >= 0.20); conf.append(ok); L.append(f"| {m} | {s} | {100 * d:+.1f} | {x} | {y} | {pp:.3g} | {'yes' if ok else 'no'} |")
        out[f"conf_{m}_{s}"] = {"diff": float(d), "p_holm": float(pp), "confirmed": ok}
    h1 = bool(all(conf)); out["h1"] = h1; L += ["", "H1 (all four): " + ("**supported**" if h1 else "**not supported**")]
    L += ["", "Exploratory: difference between models at 1000 tokens (Phi minus Qwen, pp)", "", "| Strategy | Difference (pp) |", "|---|---|"]
    for s in ["full"] + STRATS:
        b = None if s == "full" else 1000
        d = np.mean([idx["phi"][(s, b, k)]["correct"] for k in keys]) - np.mean([idx["qwen"][(s, b, k)]["correct"] for k in keys]); L.append(f"| {s} | {100 * d:+.1f} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
