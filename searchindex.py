"""Local BM25-lite index and federated merge (stdlib only).

Each node keeps a *local* index over the artifacts it holds;
:meth:`LocalIndex.search` ranks documents with BM25 (``k1=1.5``,
``b=0.75``).  :func:`federated_search` fans a query out over several
indexes, dedupes by ``doc_id`` keeping the maximum score, and returns
the merged top-k.  In the deployed design a node daemon exposes its
own ``LocalIndex`` over topic peers (see ``docs/DISTRIBUTED.md``:
"Local indexes per node ... federated queries fan out to topic peers
and merge results -- no central index"); transport is intentionally
not implemented here.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

__all__ = ["LocalIndex", "federated_search", "tokenize"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens: ``[a-z0-9]+`` runs of ``text``."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


class LocalIndex:
    """In-memory BM25-lite index.

    ``add(doc_id, text)`` indexes (or replaces) a document;
    ``search(query, k)`` returns ``[(doc_id, score), ...]`` sorted by
    descending score (ties by ``doc_id``), with only positive scores.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self._docs: dict[str, Counter[str]] = {}
        self._doc_lens: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._docs)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._docs

    def _remove(self, doc_id: str) -> None:
        counter = self._docs.pop(doc_id, None)
        if counter is None:
            return
        self._total_len -= self._doc_lens.pop(doc_id, 0)
        for term in counter:
            remaining = self._df.get(term, 0) - 1
            if remaining > 0:
                self._df[term] = remaining
            else:
                self._df.pop(term, None)

    def add(self, doc_id: str, text: str) -> None:
        """Index ``text`` under ``doc_id`` (re-adding replaces the doc)."""
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("doc_id must be a non-empty str")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if doc_id in self._docs:
            self._remove(doc_id)
        tokens = tokenize(text)
        counter: Counter[str] = Counter(tokens)
        self._docs[doc_id] = counter
        self._doc_lens[doc_id] = len(tokens)
        self._total_len += len(tokens)
        for term in counter:
            self._df[term] += 1

    def add_artifact_text(self, doc_id: str, text: str) -> None:
        """Alias for :meth:`add`, for artifact text payloads."""
        self.add(doc_id, text)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """BM25 ranking for ``query``: top-k ``(doc_id, score)``, score > 0."""
        try:
            k = int(k)
        except Exception:
            return []
        if k <= 0 or not query:
            return []
        if not isinstance(query, str):
            return []
        # Unique query terms, in first-appearance order.
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or not self._docs:
            return []
        n_docs = len(self._docs)
        avgdl = self._total_len / n_docs if n_docs else 0.0
        if avgdl <= 0:
            return []
        scores: dict[str, float] = {}
        k1, b = self.k1, self.b
        for term in terms:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_id, counter in self._docs.items():
                freq = counter.get(term, 0)
                if not freq:
                    continue
                doc_len = self._doc_lens[doc_id]
                denom = freq + k1 * (1.0 - b + b * doc_len / avgdl)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * freq * (k1 + 1.0) / denom
        ranked = [(doc_id, score) for doc_id, score in scores.items() if score > 0]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:k]


def federated_search(
    query: str, indexes: Iterable[LocalIndex], k: int = 10
) -> list[tuple[str, float]]:
    """Merge ``search`` results across indexes.

    Dedupes by ``doc_id`` keeping the maximum score across indexes,
    sorts by descending score (ties by ``doc_id``) and returns top-k.
    """
    try:
        k = int(k)
    except Exception:
        return []
    if k <= 0 or indexes is None:
        return []
    best: dict[str, float] = {}
    for index in indexes:
        if index is None:
            continue
        try:
            results = index.search(query, k=10**9)
        except TypeError:
            try:
                results = index.search(query)
            except Exception:
                continue
        except Exception:
            continue
        for doc_id, score in results:
            if score > best.get(doc_id, float("-inf")):
                best[doc_id] = float(score)
    merged = [(doc_id, score) for doc_id, score in best.items() if score > 0]
    merged.sort(key=lambda item: (-item[1], item[0]))
    return merged[:k]
