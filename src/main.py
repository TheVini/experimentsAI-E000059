"""E000059: tool-output truncation on real tool logs with two local models.

python -m src.main --stage smoke|final --model qwen|phi
Logs: results/reallogs.json (python -m src.reallogs). Scoring rule fixed before the run: unit-tolerant (a fact may be followed by letters, not by a digit).
"""
import argparse, json, re, time
from pathlib import Path

from . import runlog
from .strategies import STRATEGIES, ntok

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [500, 1000, 2000]


def correct(ans, facts):
    return all(re.search(r"(?<![\w.-])" + re.escape(f) + r"(?!\d)", ans, re.I) for f in facts)


def build(stage):
    rows = json.loads((ROOT / "results" / ("reallogs_smoke.json" if stage == "smoke" else "reallogs.json")).read_text(encoding="utf-8"))
    items = []
    for r in rows:
        text, q = r["text"], r["question"]
        arms = [("full", None, text)] + [(n, b, fn(text, b, q)) for n, fn in STRATEGIES.items() for b in BUDGETS]
        for name, b, tr in arms:
            items.append({"kind": r["kind"], "seed": r["seed"], "pos": r["pos"], "key_pos": r["key_pos"], "strategy": name, "budget": b, "tokens": ntok(tr),
                          "full_tokens": ntok(text), "key_kept": bool(r["key"]) and r["key"] in tr, "facts": r["facts"], "prompt": f"Tool output:\n{tr}\nQuestion: {q}"})
    return items


def run(stage, model):
    from .llm import load, chat, MODELS
    info = runlog.start_info(); t0 = time.time(); items = build(stage)
    llm = load(model, max_len=7680); tk = llm.get_tokenizer()
    for it in items:
        it["overflow"] = len(tk.encode(it["prompt"])) > 7600
    ok = [it for it in items if not it["overflow"]]; answers = []
    for i in range(0, len(ok), 128):
        answers += chat(llm, [it["prompt"] for it in ok[i:i + 128]]); print(min(i + 128, len(ok)), "/", len(ok), round(time.time() - t0), "s", flush=True)
    amap = {id(it): a for it, a in zip(ok, answers)}
    for it in items:
        it["answer"] = amap.get(id(it), ""); it["correct"] = (not it["overflow"]) and correct(it["answer"], it["facts"]); del it["prompt"]
    out = ROOT / "results" / (f"smoke_{model}.json" if stage == "smoke" else f"raw_{model}.json"); out.write_text(json.dumps(items), encoding="utf-8")
    runlog.write({**info, "stage": stage, "model": MODELS[model][0], "prompts": len(items), "duration_s": round(time.time() - t0, 1)})
    for s, b in [("full", None), ("head_tail", 1000), ("errors", 1000), ("grep_q", 1000)]:
        v = [it for it in items if it["strategy"] == s and it["budget"] == b]
        print(model, s, b, round(100 * sum(it["correct"] for it in v) / len(v), 1), "overflow", sum(it["overflow"] for it in v))
    print("done", stage, model, len(items), round(time.time() - t0), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["smoke", "final"], required=True); ap.add_argument("--model", choices=["qwen", "phi"], required=True)
    a = ap.parse_args(); run(a.stage, a.model)
