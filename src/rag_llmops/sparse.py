"""BM25 as sparse vectors, scored by Qdrant.

Each chunk is stored with a sparse vector next to its dense one: one entry
per word stem, weighted by BM25 term frequency saturation. Qdrant multiplies
by IDF at query time (Modifier.IDF on the sparse vector), so the full BM25
score is computed inside Qdrant and nothing is rebuilt in Python per query.

The query side only marks which stems are present (weight 1); BM25 weights
belong to documents. Ingestion and queries must tokenize identically, which
is why both go through this module.
"""

import re
import zlib
from collections import Counter

import Stemmer

# Same stopwords as the bm25s retriever used for hybrid search in Python.
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_stemmer = Stemmer.Stemmer("english")

# BM25 defaults (Robertson et al.; also bm25s and Lucene).
K1 = 1.2
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, stem."""
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in STOPWORDS]
    return _stemmer.stemWords(words)


def token_id(token: str) -> int:
    """Stable id for a stem (CRC32: the same across processes and machines)."""
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def average_length(texts: list[str]) -> float:
    lengths = [len(tokenize(t)) for t in texts]
    return sum(lengths) / len(lengths) if lengths else 1.0


def encode_document(text: str, avg_len: float) -> tuple[list[int], list[float]]:
    """BM25 term-frequency weights of one chunk."""
    tokens = tokenize(text)
    length = len(tokens)
    norm = K1 * (1 - B + B * length / avg_len) if avg_len else K1
    counts = Counter(token_id(t) for t in tokens)
    indices = sorted(counts)
    values = [counts[i] * (K1 + 1) / (counts[i] + norm) for i in indices]
    return indices, values


def encode_query(text: str) -> tuple[list[int], list[float]]:
    """One entry per distinct stem of the query, weight 1."""
    indices = sorted({token_id(t) for t in tokenize(text)})
    return indices, [1.0] * len(indices)


def document_encoder(avg_len: float):
    """Batch encoder in the form LlamaIndex's Qdrant store expects."""
    def encode(texts: list[str]):
        pairs = [encode_document(t, avg_len) for t in texts]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    return encode


def query_encoder(texts: list[str]):
    pairs = [encode_query(t) for t in texts]
    return [p[0] for p in pairs], [p[1] for p in pairs]
