"""Local BM25-lite index and federated merge (stdlib only).

Each node keeps a *local* index over the artifacts it holds;
:meth:`LocalIndex.search` ranks documents with BM25 (``k1=1.5``,
``b=0.75``).  :func:`federated_search` fans a query out over several
indexes and merges them with Reciprocal Rank Fusion (RRF): per-index
BM25 raw scores are *incomparable* across indexes (corpus sizes/IDF
differ, so a hostile tiny or stuffed index inflated its documents'
raw scores), so fusion uses only each index's ranking --
``score(doc) = sum over indexes of 1 / (60 + rank)`` with rank
starting at 1 -- deduped by ``doc_id`` by fused sum.  In the deployed
design a node daemon exposes its own ``LocalIndex`` over topic peers
(see ``docs/DISTRIBUTED.md``: "Local indexes per node ... federated
queries fan out to topic peers and merge results -- no central
index"); transport is intentionally not implemented here.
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
    """Merge ``search`` results across indexes via Reciprocal Rank Fusion.

    For each index, take its ranking (fetched deeper than ``k`` — at
    least top-100 per index — then truncate after fusion, so the
    result is prefix-stable in ``k``); the fused
    score for a ``doc_id`` is ``sum over indexes of 1 / (60 + rank)``
    with ``rank`` starting at 1 in each index's ranking.  Raw per-index
    BM25 scores are never compared across indexes (they are
    incomparable between corpora -- the old max-raw-score merge let a
    hostile tiny/stuffed index win; see docs/REVIEW.md #16).  Documents
    are deduped by ``doc_id`` by their fused sum, sorted by descending
    fused score (ties by ``doc_id``), and the top-k is returned.

    Raises ``ValueError`` unless ``1 <= k <= 1000``.
    """
    if isinstance(k, bool):
        raise ValueError(f"k must satisfy 1 <= k <= 1000, got {k!r}")
    if isinstance(k, float) and not k.is_integer():
        raise ValueError(f"k must satisfy 1 <= k <= 1000, got {k!r}")
    try:
        k_int = int(k)  # type: ignore[arg-type]
    except Exception as exc:
        raise ValueError(f"k must satisfy 1 <= k <= 1000, got {k!r}") from exc
    if not 1 <= k_int <= 1000:
        raise ValueError(f"k must satisfy 1 <= k <= 1000, got {k!r}")
    if indexes is None:
        return []
    # Fetch a deeper per-index ranking than k (at least 100, capped at
    # the 1000 validation bound) so truncating to k after fusion is
    # prefix-stable: federated(k=1) is the head of federated(k=10).
    # Fetching only top-k per index would break that (a doc ranked 2nd
    # in two indexes can fuse above both indexes' winners).
    depth = min(1000, max(k_int, 100))
    fused: dict[str, float] = {}
    for index in indexes:
        if index is None:
            continue
        try:
            results = index.search(query, k=depth)
        except TypeError:
            try:
                results = index.search(query)
            except Exception:
                continue
            if results:
                results = list(results)[:depth]
        except Exception:
            continue
        if not results:
            continue
        for rank, (doc_id, _score) in enumerate(results, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (60 + rank)
    merged = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return merged[:k_int]
