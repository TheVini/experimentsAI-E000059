"""Truncation strategies: every one returns text of at most `budget` o200k tokens (line-based)."""
import math
import re

import tiktoken

ENC = tiktoken.get_encoding("o200k_base")
ERR = re.compile(r"error|fail|fatal|exception|traceback|nan\b|inf\b|diverg|critical|conflict|undefined|unresolved|status=5\d\d", re.I)
WORD = re.compile(r"[a-z0-9_]+")
STOP = {"the", "a", "an", "of", "and", "what", "which", "was", "is", "at", "in", "to", "did", "first", "with", "on", "for", "give", "answer", "briefly"}


def ntok(s):
    return len(ENC.encode(s))


def _fit(lines, budget):
    out, used = [], 0
    for ln in lines:
        c = ntok(ln) + 1
        if used + c > budget:
            break
        out.append(ln)
        used += c
    return out


def head(text, budget, q=None):
    return "\n".join(_fit(text.split("\n"), budget)) + "\n"


def tail(text, budget, q=None):
    return "\n".join(reversed(_fit(list(reversed(text.split("\n"))), budget))) + "\n"


def head_tail(text, budget, q=None):
    lines = text.split("\n")
    marker = "[... lines omitted ...]"
    h = _fit(lines, budget // 2 - 6)
    t = list(reversed(_fit(list(reversed(lines[len(h):])), budget // 2 - 6)))
    return "\n".join(h + [marker] + t) + "\n"


def errors(text, budget, q=None):
    """Lines matching generic error patterns (plus 1 line of context) and the last 5 lines, in order."""
    lines = text.split("\n")
    keep = set(range(max(0, len(lines) - 5), len(lines)))
    for i, ln in enumerate(lines):
        if ERR.search(ln):
            keep.update({max(0, i - 1), i})
    order = sorted(keep)
    picked, used = [], 0
    # fill by priority: matching lines first (in order), then context/tail
    for i in order:
        c = ntok(lines[i]) + 1
        if used + c > budget:
            continue
        picked.append(i)
        used += c
    return "\n".join(lines[i] for i in picked) + "\n"


def grep_q(text, budget, q=None):
    """Lines ranked by TF-IDF-like overlap with the question words; kept in original order."""
    lines = text.split("\n")
    qw = [w for w in WORD.findall((q or "").lower()) if w not in STOP]
    df = {w: sum(1 for ln in lines if w in ln.lower()) for w in qw}
    score = []
    for i, ln in enumerate(lines):
        low = ln.lower()
        s = sum(math.log(1 + len(lines) / (1 + df[w])) for w in qw if w in low)
        score.append((s, -i, i))
    chosen, used = set(), 0
    for s, _, i in sorted(score, reverse=True):
        if s <= 0:
            break
        c = ntok(lines[i]) + 1
        if used + c > budget:
            continue
        chosen.add(i)
        used += c
    return "\n".join(lines[i] for i in sorted(chosen)) + "\n"


STRATEGIES = {"head": head, "tail": tail, "head_tail": head_tail, "errors": errors, "grep_q": grep_q}
