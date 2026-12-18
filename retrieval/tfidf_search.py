import os
import json
import pickle
import hashlib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Default paths (used when no video URL is passed)
TFIDF_MODEL_PATH = "retrieval/tfidf_vectorizer.pkl"
TFIDF_DATA_PATH = "retrieval/tfidf_corpus.pkl"
TFIDF_CACHE_DIR = "data/embeddings/tfidf/"


def _get_tfidf_paths(url=None):
    """Return per-video TF-IDF cache paths when URL is provided, else default paths."""
    if not url:
        return TFIDF_MODEL_PATH, TFIDF_DATA_PATH
    url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()
    return (
        os.path.join(TFIDF_CACHE_DIR, f"{url_hash}_vectorizer.pkl"),
        os.path.join(TFIDF_CACHE_DIR, f"{url_hash}_corpus.pkl"),
    )


def fit_tfidf_vectorizer(chunks, url=None):
    """
    Fit the TF-IDF vectorizer on the provided chunks and save the model.

    Args:
        chunks (list): List of transcript chunks with text fields.
        url (str, optional): Video URL to scope the saved model per video.
    """
    texts = [chunk["text"] for chunk in chunks]
    vectorizer = TfidfVectorizer().fit(texts)
    vectors = vectorizer.transform(texts)

    model_path, data_path = _get_tfidf_paths(url)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(data_path, "wb") as f:
        pickle.dump((texts, vectors, chunks), f)

    return vectorizer, vectors


def load_tfidf_model(url=None):
    """Load the TF-IDF model and corpus data."""
    model_path, data_path = _get_tfidf_paths(url)
    if not os.path.exists(model_path) or not os.path.exists(data_path):
        raise FileNotFoundError("TF-IDF model or corpus data not found")

    with open(model_path, "rb") as f:
        vectorizer = pickle.load(f)
    with open(data_path, "rb") as f:
        texts, vectors, chunks = pickle.load(f)

    return vectorizer, texts, vectors, chunks


def tfidf_search(query, k=3, url=None):
    """
    Search for relevant content using TF-IDF and cosine similarity.

    Args:
        query (str): The query string.
        k (int): Number of results to return.
        url (str, optional): Video URL for per-video index lookup.

    Returns:
        list: List of relevant chunks.
    """
    vectorizer, _, vectors, chunks = load_tfidf_model(url=url)
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, vectors).flatten()
    if len(scores) == 0:
        return []
    top_k = min(k, len(scores))
    top_indices = scores.argsort()[-top_k:][::-1]

    return [chunks[i] for i in top_indices if scores[i] > 0.1]


def embed_query_text(query, url=None):
    """
    Convert query string to its TF-IDF representation.
    Compatible with the RetrievalFactory pattern.
    """
    vectorizer, _, _, _ = load_tfidf_model(url=url)
    query_vec = vectorizer.transform([query]).toarray()[0]
    return query_vec


def load_embeddings(url, modality="text"):
    """
    Load or build TF-IDF vectors for a specific video URL.
    """
    if modality != "text":
        raise ValueError(f"TF-IDF retrieval only supports 'text' modality, not '{modality}'")

    try:
        _, _, vectors, _ = load_tfidf_model(url=url)
        return vectors
    except FileNotFoundError:
        from models.whisper_transcriber import generate_segments_filename

        segments_path = generate_segments_filename(url)
        if not os.path.exists(segments_path):
            raise FileNotFoundError(f"No transcript file found for URL: {url}")

        with open(segments_path, "r", encoding="utf-8") as f:
            segments = json.load(f)

        _, vectors = fit_tfidf_vectorizer(segments, url=url)
        return vectors


def build_tfidf_index(vectors):
    """
    Match the RetrievalFactory index API (TF-IDF vectors serve as the index).
    """
    return vectors


def search_tfidf(index, query_embedding, top_k=3):
    """
    Search TF-IDF vectors using cosine similarity.

    Returns:
        tuple: (indices, distances) where distance = 1.0 - cosine_similarity.
    """
    vectors = index
    if vectors.shape[0] == 0 or top_k <= 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    if len(query_embedding.shape) == 1:
        query_embedding = query_embedding.reshape(1, -1)

    scores = cosine_similarity(query_embedding, vectors).flatten()
    effective_k = min(top_k, len(scores))
    top_indices = scores.argsort()[-effective_k:][::-1]
    top_scores = scores[top_indices]

    distances = 1.0 - top_scores
    return top_indices, distances
