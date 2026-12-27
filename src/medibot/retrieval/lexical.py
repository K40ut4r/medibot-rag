"""Keyword retrieval (BM25) and comparison-question splitting.

Dense embeddings find passages that *mean* the same thing, even across languages, but
can rank an exact term ("sedentary", "glucides") below vaguer passages. BM25 finds exact
terms in the question's own language. Both candidate lists go to the cross-encoder, which
decides; BM25 only widens what it gets to see.

BM25 is small enough to implement here (1,700 passages): no extra dependency.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

STOPWORDS = set(
    # English
    "the a an and or of to in on for with is are was be been what which who how why when does do did can could "
    "should would my your i you it its this that these those there their them they we our from by as at about into "
    "than then so not no more most much many any some all each other such between difference "
    # French
    "le la les un une des du de d l et ou en au aux pour par sur dans avec est sont quel quelle quels quelles "
    "comment pourquoi quand combien que qui quoi ce cet cette ces mon ma mes ton ta tes son sa ses leur leurs je "
    "tu il elle nous vous ils elles ne pas plus moins entre différence faut peut doit faire"
    .split()
) | {
    # Arabic
    "في", "من", "على", "إلى", "عن", "ما", "ماذا", "هل", "كيف", "لماذا", "هو", "هي", "التي", "الذي", "و", "أو",
    "مع", "بين", "الفرق", "هذا", "هذه", "ذلك", "كل", "أي", "لا", "أن", "إن", "كان", "يمكن", "هناك",
}
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")


def _fold(token: str) -> str:
    """Lowercase, strip Latin accents and Arabic diacritics, light plural/article stripping."""
    token = token.lower()
    if re.search(r"[\u0600-\u06FF]", token):
        token = _ARABIC_DIACRITICS.sub("", token)
        token = re.sub("[أإآ]", "ا", token).replace("ة", "ه").replace("ى", "ي")
        for prefix in ("وال", "بال", "لل", "ال"):
            if token.startswith(prefix) and len(token) - len(prefix) >= 3:
                token = token[len(prefix):]
                break
        return token
    token = "".join(c for c in unicodedata.normalize("NFKD", token) if not unicodedata.combining(c))
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [t for t in (_fold(w) for w in _TOKEN.findall(text)) if len(t) > 1 and t not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        if not terms:
            return []
        scores = []
        for i, (doc, length) in enumerate(zip(self.docs, self.lengths, strict=True)):
            s = 0.0
            for term in terms:
                f = doc.get(term)
                if f:
                    s += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


_COMPARISON = [
    re.compile(r"\bdifferences? between (?:the )?(.+?) and (?:the )?(.+?)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"^(?:what is )?(.+?)\s+(?:vs\.?|versus)\s+(.+?)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"\bdifférences? entre (?:les? |la |l'|des )?(.+?) et (?:les? |la |l'|des )?(.+?)\s*[?.!]*$", re.IGNORECASE),
    re.compile(r"الفرق بين (.+?) و\s*(.+?)\s*[؟?.!]*$"),
]


def comparison_parts(question: str) -> list[str]:
    """'What is the difference between carbohydrates and proteins?' -> ['carbohydrates', 'proteins']."""
    for pattern in _COMPARISON:
        match = pattern.search(question.strip())
        if match:
            parts = [p.strip(" ,;:") for p in match.groups()]
            if all(2 <= len(p) <= 60 for p in parts):
                return parts
    return []
