"""TF-IDF word + character n-gram vectorization with pure-Python and optional sklearn backends."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

SparseVec = dict[str, float]

STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "get",
        "got",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "let",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "please",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_NON_WORD_SPACE_RE = re.compile(r"\s+")


def sklearn_available() -> bool:
    """Return True if optional numpy and scikit-learn dependencies can be imported."""
    try:
        import numpy  # noqa: F401
        import sklearn  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_backend(requested: str = "auto") -> str:
    """Resolve the active compute backend ('pure' or 'sklearn')."""
    req = requested.lower().strip()
    if req == "pure":
        return "pure"
    if req == "sklearn":
        if not sklearn_available():
            raise RuntimeError(
                "Requested backend 'sklearn' requires optional dependencies: pip install 'errcluster[ml]'"
            )
        return "sklearn"
    if req == "auto":
        return "sklearn" if sklearn_available() else "pure"
    raise ValueError(f"Unknown backend '{requested}'. Choose 'auto', 'pure', or 'sklearn'.")


def tokenize_words(text: str, remove_stopwords: bool = True) -> list[str]:
    """Extract lowercase alphanumeric word tokens."""
    tokens = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
    if remove_stopwords:
        return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]
    return [tok for tok in tokens if len(tok) > 0]


def extract_features(
    text: str,
    word_ngrams: tuple[int, int] = (1, 2),
    char_ngrams: tuple[int, int] = (3, 5),
    max_char_features: int = 80,
) -> tuple[Counter[str], Counter[str]]:
    """Extract separate word n-gram and character n-gram term frequencies.

    Returns (word_counts, char_counts). Word features are prefixed with `w:` and
    character features with `c:` so downstream cluster labeling can prioritize
    human-readable word terms while clustering still benefits from char n-grams.
    """
    words = tokenize_words(text, remove_stopwords=True)
    word_counts: Counter[str] = Counter()
    lo_w, hi_w = word_ngrams
    for n in range(lo_w, hi_w + 1):
        if n <= len(words):
            for i in range(len(words) - n + 1):
                gram = " ".join(words[i : i + n])
                word_counts[f"w:{gram}"] += 1

    normalized = _NON_WORD_SPACE_RE.sub(" ", text.lower().strip())
    char_counts: Counter[str] = Counter()
    lo_c, hi_c = char_ngrams
    if normalized:
        padded = f" {normalized} "
        # Cap length to keep feature extraction fast on very large outputs
        if len(padded) > 600:
            padded = padded[:600]
        raw_chars: Counter[str] = Counter()
        for n in range(lo_c, hi_c + 1):
            if n <= len(padded):
                for i in range(len(padded) - n + 1):
                    gram = padded[i : i + n]
                    if gram.strip():
                        raw_chars[f"c:{gram}"] += 1
        for feat, count in raw_chars.most_common(max_char_features):
            char_counts[feat] = count

    return word_counts, char_counts


@dataclass(slots=True)
class VectorizationResult:
    """Normalized sparse TF-IDF vectors plus vocabulary IDF metadata."""

    vectors: list[SparseVec]
    idf: dict[str, float]
    backend: str = "pure"


def build_tfidf_vectors(
    texts: list[str],
    word_weight: float = 1.0,
    char_weight: float = 0.25,
    word_ngrams: tuple[int, int] = (1, 2),
    char_ngrams: tuple[int, int] = (3, 5),
    max_features: int = 2000,
    min_df: int = 1,
) -> VectorizationResult:
    """Build L2-normalized sparse TF-IDF vectors combining word and char n-grams."""
    n_docs = len(texts)
    if n_docs == 0:
        return VectorizationResult(vectors=[], idf={}, backend="pure")

    doc_word_counts: list[Counter[str]] = []
    doc_char_counts: list[Counter[str]] = []
    df_counts: Counter[str] = Counter()

    for text in texts:
        wc, cc = extract_features(text, word_ngrams=word_ngrams, char_ngrams=char_ngrams)
        doc_word_counts.append(wc)
        doc_char_counts.append(cc)
        for term in wc:
            df_counts[term] += 1
        for term in cc:
            df_counts[term] += 1

    # Filter by min_df and cap vocabulary size (favoring document frequency & words)
    eligible = [
        (term, df)
        for term, df in df_counts.items()
        if df >= min_df
    ]
    if len(eligible) > max_features:
        eligible.sort(
            key=lambda item: (0 if item[0].startswith("w:") else 1, -item[1], item[0])
        )
        eligible = eligible[:max_features]

    vocab = {term for term, _ in eligible}
    idf: dict[str, float] = {
        term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        for term, df in eligible
    }

    vectors: list[SparseVec] = []
    for wc, cc in zip(doc_word_counts, doc_char_counts, strict=True):
        vec: SparseVec = {}
        for term, count in wc.items():
            if term in vocab:
                tf = 1.0 + math.log(count)
                vec[term] = tf * idf[term] * word_weight
        for term, count in cc.items():
            if term in vocab:
                tf = 1.0 + math.log(count)
                vec[term] = tf * idf[term] * char_weight
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0.0:
            inv = 1.0 / norm
            for term in list(vec.keys()):
                vec[term] *= inv
        vectors.append(vec)

    return VectorizationResult(vectors=vectors, idf=idf, backend="pure")


def transform_with_idf(
    texts: list[str],
    idf: dict[str, float],
    word_weight: float = 1.0,
    char_weight: float = 0.25,
) -> list[SparseVec]:
    """Project texts into an existing IDF vocabulary space."""
    vectors: list[SparseVec] = []
    for text in texts:
        wc, cc = extract_features(text)
        vec: SparseVec = {}
        for term, count in wc.items():
            if term in idf:
                vec[term] = (1.0 + math.log(count)) * idf[term] * word_weight
        for term, count in cc.items():
            if term in idf:
                vec[term] = (1.0 + math.log(count)) * idf[term] * char_weight
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0.0:
            inv = 1.0 / norm
            for term in list(vec.keys()):
                vec[term] *= inv
        vectors.append(vec)
    return vectors


def cosine_similarity(a: SparseVec, b: SparseVec) -> float:
    """Cosine similarity between two L2-normalized sparse vectors."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = 0.0
    for k, v in a.items():
        bv = b.get(k)
        if bv is not None:
            dot += v * bv
    return max(0.0, min(1.0, dot))


def cosine_distance(a: SparseVec, b: SparseVec) -> float:
    """Cosine distance in [0, 1] between two L2-normalized sparse vectors."""
    return 1.0 - cosine_similarity(a, b)


def mean_centroid(vectors: list[SparseVec]) -> SparseVec:
    """Compute the L2-normalized mean centroid of sparse vectors."""
    if not vectors:
        return {}
    acc: dict[str, float] = {}
    for vec in vectors:
        for k, v in vec.items():
            acc[k] = acc.get(k, 0.0) + v
    norm = math.sqrt(sum(v * v for v in acc.values()))
    if norm == 0.0:
        return {}
    inv = 1.0 / norm
    return {k: v * inv for k, v in acc.items()}


def sklearn_tfidf_matrix(texts: list[str]) -> tuple[Any, list[str]]:
    """Build combined word+char TF-IDF matrix using scikit-learn (optional backend)."""
    from scipy.sparse import hstack  # type: ignore[import-not-found]
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-not-found]

    word_vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=1500,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        ngram_range=(3, 5),
        max_features=1000,
        sublinear_tf=True,
    )
    w_mat = word_vec.fit_transform(texts)
    c_mat = char_vec.fit_transform(texts) * 0.25
    combined = hstack([w_mat, c_mat]).tocsr()
    names = [f"w:{t}" for t in word_vec.get_feature_names_out()] + [
        f"c:{t}" for t in char_vec.get_feature_names_out()
    ]
    return combined, names
