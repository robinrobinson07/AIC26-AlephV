from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D")


def tokenize(text: str, *, accent_fallback: bool = True) -> List[str]:
    raw = [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]
    if not accent_fallback:
        return raw
    out = list(raw)
    # Accent-fallback terms are prefixed so exact Vietnamese tokens still receive
    # their own IDF while OCR/ASR strings missing diacritics can rescue recall.
    for token in raw:
        plain = strip_accents(token)
        if plain != token:
            out.append("~" + plain)
    return out


@dataclass
class BM25Hit:
    index: int
    score: float


class BM25Index:
    """Dependency-free inverted BM25 index for OCR/ASR/metadata.

    V2 scanned every document once per query token (O(|Q|*N)).  This version
    stores posting lists and only touches documents containing a query term.
    The API is intentionally unchanged.
    """

    def __init__(self, documents: Sequence[str], *, k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1 = float(k1)
        self.b = float(b)

        doc_len = np.zeros(len(self.documents), dtype=np.float32)
        postings_tmp: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        df: Dict[str, int] = defaultdict(int)

        for i, doc in enumerate(self.documents):
            toks = tokenize(doc)
            doc_len[i] = len(toks)
            counts = Counter(toks)
            for term, freq in counts.items():
                postings_tmp[term].append((i, int(freq)))
                df[term] += 1

        self.doc_len = doc_len
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 1.0
        n = max(len(self.documents), 1)
        self.idf = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for term, pairs in postings_tmp.items():
            idx = np.fromiter((x[0] for x in pairs), dtype=np.int32, count=len(pairs))
            freq = np.fromiter((x[1] for x in pairs), dtype=np.float32, count=len(pairs))
            self.postings[term] = (idx, freq)

    def __len__(self) -> int:
        return len(self.documents)

    def scores(self, query: str) -> np.ndarray:
        if not self.documents:
            return np.zeros(0, dtype=np.float32)
        scores = np.zeros(len(self.documents), dtype=np.float32)
        qterms = Counter(tokenize(query))
        avgdl = max(self.avgdl, 1e-6)

        for term, qfreq in qterms.items():
            idf = self.idf.get(term)
            posting = self.postings.get(term)
            if idf is None or posting is None:
                continue
            idx, f = posting
            dl = self.doc_len[idx]
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
            contrib = float(qfreq) * float(idf) * (f * (self.k1 + 1.0) / denom)
            scores[idx] += contrib.astype(np.float32, copy=False)
        return scores

    def search(self, query: str, top_k: int = 100) -> List[BM25Hit]:
        scores = self.scores(query)
        if scores.size == 0 or not np.any(scores > 0):
            return []
        k = min(int(top_k), scores.size)
        idx = np.argpartition(scores, -k)[-k:]
        idx = idx[np.argsort(scores[idx])[::-1]]
        return [BM25Hit(int(i), float(scores[i])) for i in idx if scores[i] > 0]
