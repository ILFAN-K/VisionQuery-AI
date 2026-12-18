import contextlib
import io
import os
import re
import json
import pickle
import hashlib

import nltk
import numpy as np
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi

# Default paths (used when no video URL is passed)
BM25_MODEL_PATH = "retrieval/bm25_model.pkl"
BM25_DATA_PATH = "retrieval/bm25_corpus.pkl"
BM25_CACHE_DIR = "data/embeddings/bm25/"
_NLTK_READY = None

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "doing", "for", "from", "had", "has", "have",
    "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "just", "me", "more", "most", "my", "no", "not",
    "of", "on", "or", "our", "out", "over", "s", "she", "should", "so", "some",
    "such", "t", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your",
})


def _ensure_nltk_tokenizer():
    """Attempt to locate or download NLTK tokenizer data once; fall back safely if offline."""
    global _NLTK_READY
    if _NLTK_READY is not None:
        return _NLTK_READY

    for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(resource)
            _NLTK_READY = True
            return True
        except LookupError:
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    nltk.download(resource.split("/")[-1], quiet=True)
                nltk.data.find(resource)
                _NLTK_READY = True
                return True
            except Exception:
                continue

    _NLTK_READY = False
    return False


def _get_bm25_paths(url=None):
    """Return per-video BM25 cache paths when URL is provided, else default paths."""
    if not url:
        return BM25_MODEL_PATH, BM25_DATA_PATH
    url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()
    return (
        os.path.join(BM25_CACHE_DIR, f"{url_hash}_model.pkl"),
        os.path.join(BM25_CACHE_DIR, f"{url_hash}_corpus.pkl"),
    )


def tokenize(text):
    """
    Tokenize text using NLTK word_tokenize (with regex fallback when offline),
    filtering punctuation and common English stopwords while retaining all
    alphanumeric tokens if a text consists solely of stopwords.
    """
    lowered = text.lower()
    raw_tokens = None
    if _ensure_nltk_tokenizer():
        try:
            raw_tokens = word_tokenize(lowered)
        except LookupError:
            raw_tokens = None
    if raw_tokens is None:
        raw_tokens = re.findall(r"\b\w+\b", lowered)

    alnum_tokens = [tok for tok in raw_tokens if any(ch.isalnum() for ch in tok)]
    content_tokens = [tok for tok in alnum_tokens if tok not in _STOPWORDS]
    return content_tokens if content_tokens else alnum_tokens


def fit_bm25_index(chunks, url=None):
    """
    Fit the BM25 model on the provided chunks and save the model.

    Args:
        chunks (list): List of transcript chunks with text fields.
        url (str, optional): Video URL to scope the saved index per video.

    Returns:
        tuple: (bm25 model, tokenized corpus)
    """
    corpus = [chunk["text"] for chunk in chunks]
    tokenized_corpus = []
    for doc in corpus:
        tokens = tokenize(doc)
        if not tokens:
            tokens = ["empty_document"]
        tokenized_corpus.append(tokens)

    bm25 = BM25Okapi(tokenized_corpus)

    model_path, data_path = _get_bm25_paths(url)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump((bm25, tokenized_corpus), f)

    with open(data_path, "wb") as f:
        pickle.dump((corpus, chunks), f)

    return bm25, tokenized_corpus


def load_bm25_model(url=None):
    """Load the BM25 model and corpus data."""
    model_path, data_path = _get_bm25_paths(url)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"BM25 model not found at {model_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"BM25 corpus data not found at {data_path}")

    try:
        with open(model_path, "rb") as f:
            bm25, tokenized_corpus = pickle.load(f)
        with open(data_path, "rb") as f:
            corpus, chunks = pickle.load(f)
        return bm25, tokenized_corpus, corpus, chunks
    except Exception as e:
        raise RuntimeError(f"Error loading BM25 model: {e}. Try regenerating the embeddings.") from e


def bm25_search(query, k=3, url=None):
    """
    Search for relevant content using BM25.

    Args:
        query (str): The query string.
        k (int): Number of results to return.
        url (str, optional): Video URL for per-video index lookup.

    Returns:
        list: List of relevant chunks.
    """
    bm25, _, _, chunks = load_bm25_model(url=url)
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    if len(scores) == 0:
        return []
    top_k = min(k, len(scores))
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    return [chunks[i] for i in top_indices if scores[i] > 0]


def embed_query_text(query):
    """
    Convert query string to tokenized form for BM25.
    Compatible with the RetrievalFactory pattern.
    """
    if not isinstance(query, str):
        query = str(query)

    tokens = tokenize(query)
    if not tokens:
        tokens = ["placeholder"]
    return tokens


def load_embeddings(url, modality="text"):
    """
    Load or create BM25 tokenized corpus for a given video URL.
    """
    if modality != "text":
        raise ValueError(f"BM25 retrieval only supports 'text' modality, not '{modality}'")

    url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()

    try:
        _, tokenized_corpus, _, _ = load_bm25_model(url=url)
        return tokenized_corpus
    except FileNotFoundError:
        segment_path = f"data/transcripts/{url_hash}_segments.json"
        if not os.path.exists(segment_path):
            raise FileNotFoundError(f"Cannot create BM25 model: Segment file not found at {segment_path}")

        with open(segment_path, "r", encoding="utf-8") as f:
            segments = json.load(f)

        _, tokenized_corpus = fit_bm25_index(segments, url=url)
        return tokenized_corpus


def build_bm25_index(tokenized_corpus, url=None):
    """
    Build or load BM25 index.
    """
    try:
        bm25, _, _, _ = load_bm25_model(url=url)
        return bm25
    except FileNotFoundError:
        if not tokenized_corpus:
            raise ValueError("Cannot create BM25 model: empty tokenized corpus")

        sanitized_corpus = [tokens if tokens else ["empty_document"] for tokens in tokenized_corpus]
        bm25 = BM25Okapi(sanitized_corpus)

        model_path, data_path = _get_bm25_paths(url)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump((bm25, sanitized_corpus), f)
        with open(data_path, "wb") as f:
            minimal_corpus = ["" for _ in range(len(sanitized_corpus))]
            minimal_chunks = [{"text": ""} for _ in range(len(sanitized_corpus))]
            pickle.dump((minimal_corpus, minimal_chunks), f)

        return bm25


def search_bm25(index, query_embedding, top_k=3):
    """
    Search using BM25 and return (indices, distances) compatible with RetrievalFactory.
    Lower distance indicates a stronger match (range 0.1 to 0.9).
    """
    bm25 = index
    tokenized_query = query_embedding

    scores = bm25.get_scores(tokenized_query)
    if len(scores) == 0 or np.max(scores) <= 0 or top_k <= 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    effective_k = min(top_k, len(scores))
    top_indices = np.argsort(scores)[-effective_k:][::-1]
    top_scores = scores[top_indices]

    max_score = np.max(scores)
    if max_score > 0:
        normalized_scores = top_scores / max_score
        unique_query_terms = set(tokenized_query)
        doc_freqs = getattr(bm25, "doc_freqs", None)
        if doc_freqs and unique_query_terms:
            coverages = np.array([
                sum(1 for t in unique_query_terms if t in doc_freqs[int(idx)]) / len(unique_query_terms)
                for idx in top_indices
            ])
        else:
            coverages = np.ones_like(normalized_scores)
        qualities = normalized_scores * coverages
        distances = 0.9 - (qualities * 0.8)
    else:
        distances = np.ones_like(top_scores) * 0.9

    return top_indices, distances
