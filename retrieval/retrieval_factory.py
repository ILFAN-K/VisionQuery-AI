"""
Retrieval Factory Module

This module provides a factory for various retrieval methods in the VisionQuery AI system.
It allows for easy switching between different retrieval methods.
"""

from enum import Enum


class RetrievalMethod(Enum):
    """Enum representing the available retrieval methods."""

    FAISS_FLAT = "FAISS Flat (In-Memory)"
    PGVECTOR_IVFFLAT = "PostgreSQL pgvector with IVFFLAT Index"
    TFIDF = "TF-IDF with Cosine Similarity"
    BM25 = "BM25 Okapi (Lexical Retrieval)"


class RetrievalFactory:
    """Factory for creating and using different retrieval methods."""

    @staticmethod
    def get_method_names():
        """Returns a list of available retrieval method names for UI display."""
        return [method.value for method in RetrievalMethod]

    @staticmethod
    def load_embeddings(url, modality="text", method=RetrievalMethod.FAISS_FLAT):
        """
        Load embeddings or build an index using the specified retrieval method.

        Args:
            url (str): The video URL.
            modality (str): "text" or "image".
            method (RetrievalMethod): The retrieval method to use.

        Returns:
            The loaded embeddings or index, depending on the method.
        """
        if method == RetrievalMethod.TFIDF and modality != "text":
            raise ValueError(f"TF-IDF retrieval only supports 'text' modality, not '{modality}'")
        if method == RetrievalMethod.BM25 and modality != "text":
            raise ValueError(f"BM25 retrieval only supports 'text' modality, not '{modality}'")

        if method == RetrievalMethod.FAISS_FLAT:
            from retrieval.faiss_search import load_embeddings, build_faiss_index

            embeddings = load_embeddings(url, modality)
            return build_faiss_index(embeddings)

        if method == RetrievalMethod.PGVECTOR_IVFFLAT:
            from retrieval.pgvector_search import load_or_create_pgvector_index

            load_or_create_pgvector_index(url, modality)
            return None

        if method == RetrievalMethod.TFIDF:
            from retrieval.tfidf_search import load_embeddings, build_tfidf_index

            vectors = load_embeddings(url, modality)
            return build_tfidf_index(vectors)

        if method == RetrievalMethod.BM25:
            from retrieval.bm25_search import load_embeddings, build_bm25_index

            corpus = load_embeddings(url, modality)
            return build_bm25_index(corpus, url=url)

        raise ValueError(f"Unsupported retrieval method: {method}")

    @staticmethod
    def search(query_embedding, url, modality="text", method=RetrievalMethod.FAISS_FLAT, top_k=3):
        """
        Search for similar embeddings using the specified retrieval method.

        Args:
            query_embedding (np.ndarray or list): The query embedding or tokens.
            url (str): The video URL.
            modality (str): "text" or "image".
            method (RetrievalMethod): The retrieval method to use.
            top_k (int): Number of top results to return.

        Returns:
            tuple: (indices, distances) of the top matches.
        """
        if method == RetrievalMethod.TFIDF and modality != "text":
            raise ValueError(f"TF-IDF retrieval only supports 'text' modality, not '{modality}'")
        if method == RetrievalMethod.BM25 and modality != "text":
            raise ValueError(f"BM25 retrieval only supports 'text' modality, not '{modality}'")

        if method == RetrievalMethod.FAISS_FLAT:
            from retrieval.faiss_search import load_embeddings, build_faiss_index, search_faiss

            embeddings = load_embeddings(url, modality)
            index = build_faiss_index(embeddings)
            return search_faiss(index, query_embedding, top_k)

        if method == RetrievalMethod.PGVECTOR_IVFFLAT:
            from retrieval.pgvector_search import search_pgvector

            return search_pgvector(query_embedding, url, modality, top_k)

        if method == RetrievalMethod.TFIDF:
            from retrieval.tfidf_search import load_embeddings, build_tfidf_index, search_tfidf

            vectors = load_embeddings(url, modality)
            index = build_tfidf_index(vectors)
            return search_tfidf(index, query_embedding, top_k)

        if method == RetrievalMethod.BM25:
            from retrieval.bm25_search import load_embeddings, build_bm25_index, search_bm25

            corpus = load_embeddings(url, modality)
            index = build_bm25_index(corpus, url=url)
            return search_bm25(index, query_embedding, top_k)

        raise ValueError(f"Unsupported retrieval method: {method}")

    @staticmethod
    def embed_query(query, method=RetrievalMethod.FAISS_FLAT, url=None):
        """
        Embed a query string into a vector or token representation.

        Args:
            query (str): The query string.
            method (RetrievalMethod): The retrieval method to use.
            url (str, optional): Video URL for per-video lexical models (TF-IDF).

        Returns:
            np.ndarray or list: The embedded or tokenized query.
        """
        if method == RetrievalMethod.FAISS_FLAT:
            from retrieval.faiss_search import embed_query_text

            return embed_query_text(query)

        if method == RetrievalMethod.PGVECTOR_IVFFLAT:
            from retrieval.pgvector_search import embed_query_text

            return embed_query_text(query)

        if method == RetrievalMethod.TFIDF:
            from retrieval.tfidf_search import embed_query_text

            return embed_query_text(query, url=url)

        if method == RetrievalMethod.BM25:
            from retrieval.bm25_search import embed_query_text

            return embed_query_text(query)

        raise ValueError(f"Unsupported retrieval method: {method}")
