"""Text helpers shared by retrieval, the groundability guard and the judge.

The judge's deterministic checks all reduce to two primitives defined here:
`contains_quote` (is this quote really in that text?) and `fact_in_answer`
(does the answer state this fact, numbers included?).
"""
from __future__ import annotations

import re

STOPWORDS = set("""a an the and or of to in on for with at by from is are was were be been being it its this that these
those as if then than but not no do does did can could should would will may might must what which who whom whose when
where why how i you we they he she me my our your their there here about into over under per any all some each other
such also have has had get got please tell show give""".split())

_num = re.compile(r"\d[\d,]*\.?\d*")


def normalize(s: str) -> str:
    s = s.lower().replace("’", "'").replace("–", "-").replace("—", "-")
    s = re.sub(r"[^a-z0-9.%$ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def tokens(s: str, keep_stop: bool = False) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", s.lower()):
        w = w.replace(",", "")
        if not keep_stop and w in STOPWORDS:
            continue
        out.append(stem(w))
    return out


def numbers(s: str) -> list[float]:
    vals = []
    for m in _num.findall(s):
        m = m.replace(",", "").rstrip(".")
        try:
            vals.append(float(m))
        except ValueError:
            pass
    return vals


def contains_quote(quote: str, text: str, min_ratio: float = 0.9) -> bool:
    """True if `quote` is (almost) a verbatim substring of `text`.

    Exact normalised containment first; otherwise a token-overlap fallback so a
    model that drops a comma or a bullet glyph is not punished, but one that
    invents content is.
    """
    q, t = normalize(quote), normalize(text)
    if not q:
        return False
    if q in t:
        return True
    qt = tokens(quote, keep_stop=True)
    if len(qt) < 4:
        return False
    tset = set(tokens(text, keep_stop=True))
    hit = sum(1 for w in qt if w in tset)
    # order-sensitive guard: require the quote's trigrams to mostly appear in order
    tri = lambda ws: {" ".join(ws[i:i + 3]) for i in range(max(len(ws) - 2, 0))}
    qtri, ttri = tri(qt), tri(tokens(text, keep_stop=True))
    tri_ratio = (len(qtri & ttri) / len(qtri)) if qtri else 0.0
    return hit / len(qt) >= min_ratio and tri_ratio >= 0.7


def fact_in_answer(fact: str, answer: str) -> bool:
    """Deterministic fact check: every number must match; most content words must appear."""
    nums_f = numbers(fact)
    if nums_f:
        nums_a = numbers(answer)
        for n in nums_f:
            if not any(abs(n - a) < 0.011 or (n != 0 and abs(n - a) / abs(n) < 1e-6) for a in nums_a):
                return False
    words_f = {w for w in tokens(fact) if not w.replace(".", "").isdigit()}
    if not words_f:
        return bool(nums_f)
    words_a = set(tokens(answer))
    return len(words_f & words_a) / len(words_f) >= 0.6


def jaccard(a: str, b: str) -> float:
    A, B = set(tokens(a)), set(tokens(b))
    return len(A & B) / len(A | B) if A | B else 0.0
